# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""TranscriptFold: the event stream folds into the right conversation items."""

from __future__ import annotations

import dataclasses
import io
import pathlib
from typing import Any

import pytest

from agent6 import child_records
from agent6.sessions import event_log, journal_operator, journal_tools
from agent6.tools import result_format, results
from agent6.ui.acp import model as acp_model
from agent6.ui.acp import updates as acp_updates
from agent6.ui.cli import console_render
from agent6.ui.web import model as web_model
from agent6.viewmodel import cache_usage, log_line, transcript, transcript_style, transcript_text
from agent6.viewmodel.session import state as viewmodel_state
from agent6.viewmodel.session import status as session_status


def _read(path: str) -> list[dict[str, object]]:
    return [
        {"type": "model.call", "actor": "worker"},
        {"type": "model.thinking_delta", "text": "let me look"},
        {"type": "model.result"},
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": path}},
        {"type": "tool.result", "name": "read_file", "ok": True, "summary": "12 bytes"},
    ]


def test_memory_tool_paths_keep_the_filename_on_every_surface() -> None:
    """Memory calls use the boundaries label before conversation and log clipping."""
    from agent6 import paths
    from agent6.viewmodel import log_line, transcript_render, transcript_style

    path = str(paths.state_base() / ("long-repo-id-" * 10) / "memory/calculator-validation.md")
    args = {"path": path, "new_string": "A fact."}
    events = [
        {"type": "tool.call", "name": "apply_edit", "args_preview": args},
        {"type": "tool.result", "name": "apply_edit", "ok": True, "summary": "created"},
    ]
    label = "repo memory/calculator-validation.md"
    item = transcript.fold_transcript(events)[0]
    assert item.arg == label
    rendered = "".join(
        text for line in transcript_style.item_lines(item, detail="collapsed") for text, _ in line
    )
    assert label in rendered
    assert label in transcript.restate(
        [{"type": "session.start", "user_task": "remember"}, *events]
    )
    assert label in log_line.render_args(args)
    turns = transcript_render.fold_conversation(
        [
            {
                "request": {
                    "body": {
                        "system": "prompt",
                        "messages": [
                            {
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "tool_use",
                                        "id": "write",
                                        "name": "apply_edit",
                                        "input": args,
                                    }
                                ],
                            }
                        ],
                    }
                },
                "response": {},
            }
        ]
    )
    assert any(label in arguments for turn in turns for _, arguments in turn.tool_calls)
    assert args["path"] == path
    for ordinary in (
        "memory/calculator-validation.md",
        "/tmp/memory/calculator-validation.md",
        str(paths.state_base() / "repo/sessions/file.md"),
        str(paths.state_base() / "repo/memory"),
        str(paths.state_base() / "repo/memory/../secrets.md"),
    ):
        assert log_line.render_args({"path": ordinary}, max_value=1000) == f"path={ordinary}"


def test_session_start_opens_the_conversation_with_the_task() -> None:
    """The task keeps its full body and clips only the collapsed rendering."""
    from agent6.viewmodel import transcript, transcript_style

    task = "x" * 230 + "\nsecond line"
    items = transcript.fold_transcript([{"type": "session.start", "user_task": task}])
    assert len(items) == 1
    assert items[0].kind == "task"
    assert items[0].body == task
    assert transcript_style.item_lines(items[0], detail="hidden") == [
        [(f"{transcript.DONE} {session_status.task_snippet(task, max_chars=200)}", "task")]
    ]
    expanded = transcript_style.item_lines(items[0], detail="expanded")
    assert task.splitlines()[0] in expanded[0][0][0]
    assert "second line" in expanded[1][0][0]
    assert transcript.fold_transcript([{"type": "session.start", "user_task": ""}]) == []


def test_done_line_says_why_a_stopped_run_ended() -> None:
    """A stop carries its journaled summary, never an earlier finish call's success prose."""
    items = transcript.fold_transcript(
        [
            {
                "type": "tool.call",
                "name": "finish_session",
                "args_preview": {"summary": "not finished"},
            },
            {
                "type": "session.stop",
                "reason": "steer_abort",
                "summary": "operator stopped after turn 3",
            },
        ]
    )
    assert items[-1].body == "operator stopped after turn 3"


def test_a_marker_inside_a_stream_does_not_repeat_the_speech() -> None:
    """A child's start notice between a call's stream and its result showed the sentence twice."""
    events: list[dict[str, object]] = [
        {"type": "model.call", "actor": "worker"},
        {"type": "model.text_delta", "text": "Two children"},
        {"type": "model.text_delta", "text": " are working."},
        {"type": "parallel.child_activity", "child": "run-p2-l1", "activity": "started"},
        {"type": "model.result", "text": "Two children are working."},
        {"type": "tool.call", "name": "read_background", "args_preview": {"wait_s": 30}},
    ]
    items = transcript.fold_transcript(events)
    assert [i.body for i in items if i.kind == "text"] == ["Two children are working."]
    assert [i.body for i in items if i.kind == "marker"] == ["child run-p2-l1 started"]


def test_tool_only_turn_has_no_empty_text_item() -> None:
    # A turn that reasons then calls a tool, emitting NO assistant text, must not
    # produce a blank `text` item -- the bug behind the empty response blocks.
    items = transcript.fold_transcript(_read("a.py"))
    kinds = [i.kind for i in items]
    assert kinds == ["thinking", "tool"]
    assert not any(i.kind == "text" and not i.body for i in items)
    tool = items[1]
    assert (tool.name, tool.arg, tool.ok, tool.detail) == ("read_file", "a.py", True, "12 bytes")


def test_verify_badge_replaces_the_tool_item() -> None:
    """A model verify call ends as one verify item carrying the gate's badge, not a tool item."""
    events: list[dict[str, Any]] = [
        {"type": "tool.call", "name": "run_verify_command", "args_preview": {}},
        {"type": "verify.start", "command": ["pytest"]},
        {"type": "verify.end", "exit_code": 0, "duration_s": 0.2},
        {"type": "tool.result", "name": "run_verify_command", "ok": True, "summary": "exit=0"},
    ]
    (item,) = transcript.fold_transcript(events)
    assert item.kind == "verify" and item.ok is True
    assert item.body == "verify: ✓ pass · 0.2s"


def test_finish_tool_becomes_the_verdict_not_a_step() -> None:
    events = [
        {"type": "tool.call", "name": "finish_session", "args_preview": {"summary": "all green"}},
        {"type": "tool.result", "name": "finish_session", "ok": True, "summary": "finish_session"},
        {"type": "session.stop", "verification": "passed", "reason": "finish_session"},
    ]
    items = transcript.fold_transcript(events)
    assert [i.kind for i in items] == ["done"]
    done = items[0]
    assert done.ok is True and done.body == "all green"
    assert done.detail == "0pt + $0 · 0 tool calls · 0 commits"


def test_a_plans_finish_summary_pairs_with_its_done_line() -> None:
    """finish_planning ends a plan with its summary as the deliverable line, paired like a run's.

    Every surface showed a bare "done" for plans.
    """
    events = [
        {
            "type": "tool.call",
            "name": "finish_planning",
            "args_preview": {"summary": "Plan seeded."},
        },
        {"type": "tool.result", "name": "finish_planning", "ok": True, "summary": "ok"},
        {"type": "session.stop", "verification": "passed", "reason": "finish_planning"},
    ]
    (done,) = transcript.fold_transcript(events)
    assert done.kind == "done" and done.ok is True and done.body == "Plan seeded."


def test_failed_tool_keeps_a_tail() -> None:
    events = [
        {"type": "tool.call", "name": "run_command", "args_preview": {"command": "ls /nope"}},
        {
            "type": "tool.result",
            "name": "run_command",
            "ok": False,
            "summary": "exit=2",
            "stderr_tail": "ls: /nope: No such file",
        },
    ]
    (item,) = transcript.fold_transcript(events)
    assert item.ok is False and "No such file" in item.tail


def _command(code: int | None, *, out: str = "", err: str = "") -> list[dict[str, Any]]:
    """Return the journal rows of a `run_command` that ran and returned `code`."""
    result = results.ExecResult(
        returncode=code, stdout=out, stderr=err, duration_s=0.0, exec_failed=False
    )
    row = journal_tools.ToolResult(
        name="run_command",
        ok=True,
        summary=result.summary(),
        call_id=1,
        **result_format.tool_result_fields("run_command", result),
    )
    argv = {"argv": ["touch", "/etc/x"]}
    return [
        {"type": "tool.call", "name": "run_command", "call_id": 1, "args_preview": argv},
        {"type": "tool.result", **row.model_dump(mode="json", exclude_none=True)},
    ]


def test_a_command_that_exits_non_zero_shows_its_error_output_on_every_surface() -> None:
    """`ok` says the command ran, so a refused `touch` showed `exit=1` and not why."""
    denied = "touch: cannot touch '/etc/x': Permission denied"
    rows = _command(1, out="partial", err=denied + "\n")
    (item,) = transcript.fold_transcript(rows)
    assert (item.ok, item.tail) == (True, denied)
    console = io.StringIO()
    view = console_render.ConsoleView(console, color=False)
    for row in rows:
        view.feed(row)
    (entry,) = web_model.conversation_items(rows)
    (call,) = acp_updates.updates_for(item)
    assert isinstance(call, acp_model.ToolCallUpdate)
    web = "".join(text for line in entry["lines"] for text, _style in line)
    assert all(denied in shown for shown in (console.getvalue(), web, call.text))
    # A command that wrote no error says why on stdout; one that passed, or still runs, as before.
    for code, out, err, tail in (
        (1, "2 failed", "\n", "2 failed"),
        (0, "3 passed", "a warning", "3 passed"),
        (None, "listening", "a warning", "listening"),
    ):
        (item,) = transcript.fold_transcript(_command(code, out=out, err=err))
        assert item.tail == tail


def test_tool_output_ansi_is_stripped_from_the_fold() -> None:
    # The fold is plain data for non-terminal surfaces (web/saved transcripts):
    # colored tool output must not leak escape sequences as literal text.
    events = [
        {"type": "tool.call", "name": "run_command", "args_preview": {"command": "pytest"}},
        {
            "type": "tool.result",
            "name": "run_command",
            "ok": True,
            "summary": "\x1b[32mok\x1b[0m",
            "stdout_tail": "\x1b[36m[Tach]\x1b[0m 10 tests \x1b[1mpass\x1b[0m",
        },
    ]
    (item,) = transcript.fold_transcript(events)
    assert "\x1b" not in item.tail and item.tail == "[Tach] 10 tests pass"
    assert "\x1b" not in item.detail and item.detail == "ok"


def test_the_scrub_is_default_deny_not_a_csi_blocklist() -> None:
    r"""Every string-carrying escape family is stripped whole; stray C0 and C1 controls drop.

    Stripping CSI alone let a demonstrated OSC 52 write the operator's clipboard from command
    stdout. \n and \t stay; plain text and cut-off payloads surface as inert text.
    """
    from agent6 import terminal

    payload = "cGF5bG9hZA=="
    assert (
        terminal.scrub_terminal_controls(f"\x1b]52;c;{payload}\x07after") == "after"
    )  # OSC 52, BEL-terminated
    assert (
        terminal.scrub_terminal_controls(f"\x1b]52;c;{payload}\x1b\\after") == "after"
    )  # OSC 52, ST-terminated
    assert terminal.scrub_terminal_controls("\x1b]0;title\x07x") == "x"  # OSC 0 (window title)
    assert terminal.scrub_terminal_controls("\x1bPq#payload\x1b\\x") == "x"  # DCS
    assert (
        terminal.scrub_terminal_controls("\x1b_apc\x1b\\x") == "x"
        and terminal.scrub_terminal_controls("\x1b^pm\x1b\\x") == "x"
    )  # APC / PM
    assert terminal.scrub_terminal_controls("\x1b[31mred\x1b[0m") == "red"  # CSI still goes
    assert (
        terminal.scrub_terminal_controls("\x9b31mx") == "31mx"
    )  # a C1 byte cannot reopen the door
    assert terminal.scrub_terminal_controls("a\rb\x07c") == "abc"  # stray \r spoofing and BEL drop
    assert terminal.scrub_terminal_controls("keep\nthese\ttwo") == "keep\nthese\ttwo"
    # Cut off mid-sequence (a stream chunk boundary): the opener's tail goes,
    # and the continuation is inert text on its own.
    assert terminal.scrub_terminal_controls(f"\x1b]52;c;{payload[:4]}") == ""
    assert terminal.scrub_terminal_controls(f"{payload[4:]}\x07done") == f"{payload[4:]}done"
    # Idempotent: re-scrubbing accumulated tails changes nothing.
    once = terminal.scrub_terminal_controls("\x1b]52;c;x\x07text\x1b[1mbold")
    assert terminal.scrub_terminal_controls(once) == once == "textbold"


def test_a_jail_degradation_is_a_marker_in_the_fold() -> None:
    """The conversation carries a degraded sandbox notice, not only the log view."""
    items = transcript.fold_transcript(
        [{"type": "jail.degraded", "detail": "fresh /proc\nmount failed"}]
    )
    assert [i.kind for i in items] == ["marker"]
    assert items[0].body == "sandbox degraded: fresh /proc mount failed"


def test_parallel_dispatched_renders_a_truthful_marker() -> None:
    """Without a recorded child count, the marker names the recorded tasks."""
    items = transcript.fold_transcript(
        [{"type": "parallel.dispatched", "group": "p1", "tasks": ["fix the bug", "add tests"]}]
    )
    (item,) = items
    assert item.kind == "marker"
    assert "dispatched 2 parallel tasks (group p1)" in item.body
    assert "listed under this session" in item.body
    assert "fix the bug" in item.body and "add tests" in item.body


def test_parallel_returned_names_child_ids_branches_shas() -> None:
    items = transcript.fold_transcript(
        [
            {
                "type": "parallel.returned",
                "group": "p1",
                "children": [
                    {"session_id": "co-p1-l1",
                     "end": {"status": "finished", "ref": "agent6/co-p1-l1", "commits": 1},
                     "merge": {"status": "merged", "sha": "abcdef1234567890"}},
                    {"session_id": "co-p1-l2",
                     "end": {"status": "finished", "ref": "agent6/co-p1-l2", "commits": 2},
                     "merge": {"status": "conflict", "conflicts": ["a.py"]}},
                    {"session_id": "co-p1-l3",
                     "end": {"status": "never_started", "error": "git clone failed"}},
                ],
            }
        ]
    )  # fmt: skip
    (item,) = items
    assert item.kind == "marker"
    assert "group p1 complete: 3 children" in item.body
    assert (
        "merged into parent chain  co-p1-l1  agent6/co-p1-l1  1 commit  abcdef123456" in item.body
    )
    assert "conflict  co-p1-l2  agent6/co-p1-l2  2 commits  merge conflict in a.py" in item.body
    assert "never started  co-p1-l3  git clone failed" in item.body


def test_a_panel_dispatch_reads_as_review_reviewers_not_children() -> None:
    """A panel lists its reviewers under the session without claiming to merge their work."""
    dispatched, merged = transcript.fold_transcript(
        [
            {
                "type": "parallel.dispatched",
                "group": "rpanel",
                "child_count": 2,
                "tasks": ["Review: security", "Review: tests"],
                "source": "panel",
            },
            {
                "type": "parallel.returned",
                "group": "run-rpanel",
                "source": "panel",
                "children": [
                    {
                        "session_id": "run-rpanel-l1",
                        "end": {"status": "finished"},
                        "merge": {"status": "no_changes"},
                    },
                    {
                        "session_id": "run-rpanel-l2",
                        "end": {"status": "failed", "error": "child deadline exceeded"},
                        "merge": {"status": "no_changes"},
                    },
                ],
            },
        ]
    )
    assert dispatched.body.splitlines()[0] == "dispatched 2 reviewers (group rpanel)"
    assert "child" not in dispatched.body and "• Review: tests" in dispatched.body
    assert merged.body.splitlines() == [
        "reviewers returned (group run-rpanel): 2",
        "returned  run-rpanel-l1",
        "failed  run-rpanel-l2  child deadline exceeded",
    ]


def test_parallel_failed_renders_the_dispatch_error_but_not_the_merge_subset() -> None:
    # A dispatch failure (carries `error`) renders; a post-merge failure (carries
    # only `children`, already shown by the merged marker) is not double-rendered.
    (item,) = transcript.fold_transcript(
        [{"type": "parallel.failed", "group": "p2", "error": "dirty tree"}]
    )
    assert item.kind == "marker" and "group p2 dispatch failed: dirty tree" in item.body
    assert (
        transcript.fold_transcript([{"type": "parallel.failed", "group": "p2", "children": [{}]}])
        == []
    )


def test_salient_arg_prefers_a_primary_key() -> None:
    assert transcript_text.salient_arg({"recursive": True, "path": "src/x.py"}) == "src/x.py"
    assert transcript_text.salient_arg({}) == ""
    assert transcript_text.salient_arg({"n": 3}) == "n=3"


def test_salient_arg_renders_argv_as_a_shell_line() -> None:
    # Not a Python list repr: the operator reads it as a command; a token with a
    # space is quoted the way a shell needs.
    assert (
        transcript_text.salient_arg({"argv": ["cargo", "build", "--release"]})
        == "cargo build --release"
    )
    assert transcript_text.salient_arg({"argv": ["echo", "a b"]}) == "echo 'a b'"


def test_salient_arg_renders_ask_user_questions_as_text() -> None:
    args = {"questions": [{"question": "Which theme?"}, {"question": "Apply to TUI?"}]}
    assert transcript_text.salient_arg(args) == "Which theme? (+1)"


def test_a_call_lists_its_arguments_only_when_the_head_leaves_some_out() -> None:
    """An expanded call repeats no argument its head already shows whole.

    Every call listed its arguments: `arguments: (none)` under a call with none, and the
    head's own path or command again under a call with only that.
    """
    whole: list[dict[str, object]] = [
        {},
        {"path": "a.py"},
        {"argv": ["make", "test"]},
        {"n": 3},
    ]
    cut: list[dict[str, object]] = [
        {"path": "a.py", "start_line": 40},
        {"argv": ["sh", "-c", "echo " + "word " * 20]},
        {"argv": ["python", "-c", "import os\nprint(os.sep)"]},
        {"questions": [{"question": "Which theme?", "options": ["dark", "light"]}]},
        {"edits": [{"old_string": "a", "new_string": "b"}]},
    ]
    for args in whole + cut:
        events = [
            {"type": "tool.call", "name": "t", "args_preview": args},
            {"type": "tool.result", "name": "t", "ok": True, "summary": "ok"},
        ]
        (item,) = transcript.fold_transcript(events)
        assert (item.args_detail == "") is (args in whole), args


def test_interleaved_tool_calls_pair_by_name() -> None:
    # A concurrent repo-scope review panel can interleave tool.call/tool.result
    # across tools; each result must pair with its own call by name, not with the
    # next pending call by position.
    events = [
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
        {"type": "tool.call", "name": "grep", "args_preview": {"pattern": "def"}},
        {"type": "tool.result", "name": "grep", "ok": False, "summary": "no match"},
        {"type": "tool.result", "name": "read_file", "ok": True, "summary": "12 bytes"},
    ]
    tools = {i.name: i for i in transcript.fold_transcript(events) if i.kind == "tool"}
    assert len(tools) == 2  # both paired; none dropped or mislabelled
    assert tools["grep"].ok is False and tools["grep"].detail == "no match"
    assert tools["read_file"].ok is True and tools["read_file"].detail == "12 bytes"


def test_same_name_concurrent_calls_pair_by_call_id() -> None:
    # Two reviewers reading different files concurrently: name-keyed pairing
    # rendered one item with crossed arg/summary and dropped the other result.
    # call_id (stamped per dispatch) pairs each result with its own call, even
    # out of call order.
    events = [
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}, "call_id": 1},
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "b.py"}, "call_id": 2},
        {
            "type": "tool.result",
            "name": "read_file",
            "ok": True,
            "summary": "b bytes",
            "call_id": 2,
        },
        {
            "type": "tool.result",
            "name": "read_file",
            "ok": False,
            "summary": "a boom",
            "call_id": 1,
        },
    ]
    tools = {i.arg: i for i in transcript.fold_transcript(events) if i.kind == "tool"}
    assert set(tools) == {"a.py", "b.py"}  # both rendered; neither dropped
    assert tools["b.py"].ok is True and tools["b.py"].detail == "b bytes"
    assert tools["a.py"].ok is False and "a boom" in tools["a.py"].detail


def test_unmatched_tool_result_is_dropped() -> None:
    # A result with no matching pending call must not crash or emit a bogus item.
    assert transcript.fold_transcript([{"type": "tool.result", "name": "ghost", "ok": True}]) == []


def test_stopped_run_done_reads_as_stopped_not_failed() -> None:
    # A steer_abort run must render "stopped", not the raw "steer_abort" nor a
    # failure -- the CLI/TUI done line shows item.name for a not-ok run.
    (done,) = transcript.fold_transcript(
        [{"type": "session.stop", "reason": "steer_abort", "verification": "unverified"}]
    )
    assert done.kind == "done" and done.ok is None and done.name == "stopped"


def test_interrupted_run_is_in_the_reason_vocabulary_and_labeled() -> None:
    """session.stop reason="interrupted" is in SessionEndReason and reads as the operator's stop."""
    from typing import get_args

    from agent6.harness import loop_snapshot

    assert "interrupted" in get_args(loop_snapshot.SessionEndReason)
    (done,) = transcript.fold_transcript(
        [{"type": "session.stop", "reason": "interrupted", "verification": "unverified"}]
    )
    assert done.kind == "done" and done.ok is None and done.name == "stopped"


def test_operator_steer_text_becomes_an_operator_item() -> None:
    """The loop's steer injection shows in the conversation as an operator turn.

    Old logs that carry only a char count yield nothing.
    """
    from agent6.viewmodel import transcript, transcript_style

    fold = transcript.TranscriptFold()
    items = fold.feed({"type": "steer.injected", "chars": 9, "text": "try it\nagain"})
    assert [i.kind for i in items] == ["operator"]
    assert items[0].body == "try it\nagain"
    for level in ("hidden", "collapsed", "expanded"):
        lines = transcript_style.item_lines(items[0], detail=level)
        flat = "".join(chunk for line in lines for chunk, _ in line)
        assert f"{transcript.OPERATOR} try it" in flat
        assert ("again" in flat) == (level == "expanded")
    # An old log without the text field adds no item.
    assert fold.feed({"type": "steer.injected", "chars": 9}) == []


def test_pins_render_once_as_harness_lines() -> None:
    """A pin shows once as a harness line where it enters the conversation.

    The execution-start announcement and each /pin; a resume boundary restating the list adds
    nothing. As an operator item the `pinned:` line was the operator's words, which an editor
    drew as a second user bubble.
    """
    from agent6.viewmodel import transcript

    fold = transcript.TranscriptFold()
    items = fold.feed({"type": "pin.restored", "pins": ["never touch tests"], "count": 1})
    assert [(i.kind, i.body) for i in items] == [("marker", "pinned: never touch tests")]
    items = fold.feed({"type": "pin.added", "text": "keep the API", "chars": 12, "count": 2})
    assert [(i.kind, i.body) for i in items] == [("marker", "pinned: keep the API")]
    restated = {"type": "pin.restored", "pins": ["never touch tests", "keep the API"]}
    assert fold.feed(restated) == []
    assert fold.feed({"type": "pin.restored", "pins": [], "count": 0}) == []


def test_an_internal_side_call_is_not_rendered_as_agent_speech() -> None:
    """Only the driving actor speaks to the operator.

    agent6 makes side calls with their own actors. The verify-command inferer
    runs before the loop even starts. Its `model.result` was folded into a
    message like any other, so an editor over ACP and the web conversation both
    opened with a bare "[]": the inferer's raw answer for "no verify command
    found", presented as the agent talking.
    """
    events: list[dict[str, object]] = [
        {"type": "model.call", "actor": "helper:verify_inferer", "model": "m"},
        {"type": "model.result", "actor": "helper:verify_inferer", "ok": True, "text": "[]"},
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "model.call", "actor": "worker", "model": "m"},
        {"type": "model.result", "actor": "worker", "ok": True, "text": "the real answer"},
    ]
    bodies = [i.body for i in transcript.fold_transcript(events) if i.kind == "text"]
    assert "the real answer" in bodies, "the driving actor must still speak"
    assert "[]" not in bodies, f"a side call was rendered as agent speech: {bodies}"


def test_a_streamed_reply_still_renders_when_the_actor_is_unnamed() -> None:
    """A stream with unlabeled deltas still belongs to the conversation.

    The guard drops a side call, not every result.
    """
    events: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "model.call", "actor": "worker"},
        {"type": "model.text_delta", "text": "streamed prose"},
        {"type": "model.result"},
    ]
    assert "streamed prose" in [
        i.body for i in transcript.fold_transcript(events) if i.kind == "text"
    ]


def test_a_focused_reviewer_speaks_only_in_its_own_session() -> None:
    reply: dict[str, object] = {
        "type": "model.result",
        "actor": "reviewer:security",
        "ok": True,
        "text": "verdict",
    }
    for mode in ("run", "reviewer"):
        events: list[dict[str, object]] = [{"type": "session.start", "mode": mode}, reply]
        replies = [item.body for item in transcript.fold_transcript(events) if item.kind == "text"]
        assert replies == (["verdict"] if mode == "reviewer" else [])


def test_streamed_deltas_are_scrubbed_even_when_a_sequence_splits() -> None:
    """The fold scrubs the concatenation of live deltas, since an escape can arrive split."""
    from agent6.viewmodel.session import state

    s = state.initial_state()
    s = state.apply_event(s, {"type": "model.call", "actor": "worker", "model": "m"})
    s = state.apply_event(s, {"type": "model.text_delta", "text": "safe \x1b]52;c;cGF5"})
    s = state.apply_event(s, {"type": "model.text_delta", "text": "bG9hZA==\x07 text"})
    assert s.last_model_call is not None
    # The opener died with its own delta; the continuation is inert text.
    assert s.last_model_call.streamed_text == "safe bG9hZA== text"
    assert "\x1b" not in s.last_model_call.streamed_text
    assert "\x07" not in s.last_model_call.streamed_text


def test_log_lines_carry_no_terminal_controls() -> None:
    """format_log_line's finished line is scrubbed; it embeds model-authored fields."""
    from agent6.viewmodel import log_line

    line = log_line.format_log_line(
        {
            "type": "tool.result",
            "name": "run_command",
            "ok": True,
            "summary": "done",
            "stdout_tail": "\x1b]52;c;cGF5bG9hZA==\x07visible",
        }
    )
    assert "\x1b" not in line and "visible" in line


def test_restate_compacts_since_the_last_operator_input() -> None:
    """`/restate` leads with the last steer, keeps prose whole and folds tools to one line.

    Everything before the last operator input stays out of frame.
    """
    events: list[dict[str, object]] = [
        {"type": "session.start", "user_task": "build the thing"},
        {"type": "model.call", "actor": "worker"},
        {"type": "model.text_delta", "text": "early work, out of frame"},
        {"type": "model.result"},
        {"type": "steer.injected", "text": "focus on the parser"},
        {"type": "model.call", "actor": "worker"},
        {"type": "model.text_delta", "text": "on it"},
        {"type": "model.result"},
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "parser.py"}},
        {"type": "tool.result", "name": "read_file", "ok": True, "summary": "12 bytes"},
        {"type": "tool.call", "name": "apply_edit", "args_preview": {"path": "parser.py"}},
        {"type": "tool.result", "name": "apply_edit", "ok": False, "summary": "no match"},
    ]
    text = transcript.restate(events)
    assert text.startswith("you said: focus on the parser")
    assert "early work" not in text
    assert "on it" in text
    assert "[ok] read_file parser.py: 12 bytes" in text
    assert "[FAILED] apply_edit parser.py: no match" in text


def test_restate_with_no_operator_input_says_so() -> None:
    assert transcript.restate([]).startswith("nothing to restate")


def test_done_item_is_a_receipt_when_the_journal_carries_the_pieces() -> None:
    """The done line names its units without repeating the last commit subject."""
    events = [
        {"type": "session.start", "ts": "2026-08-09T20:00:00+00:00", "user_task": "t"},
        {"type": "tool.call", "name": "apply_edit", "args_preview": {"path": "a.py"}},
        {"type": "tool.result", "name": "apply_edit", "ok": True, "summary": "ok"},
        {"type": "budget.update", "usd_total": 0.0112},
        {
            "type": "checkpoint.committed",
            "sha": "abc123",
            "subject": "fix median for even length",
        },
        {"type": "diff.updated", "sha": "abc123", "patch": "@@ -1 +1 @@\n-y\n+x\n"},
        {"type": "tool.call", "name": "finish_session", "args_preview": {"summary": "Fixed."}},
        {
            "type": "session.stop",
            "ts": "2026-08-09T20:00:45+00:00",
            "reason": "finish_session",
            "verification": "passed",
        },
    ]
    done = next(it for it in transcript.fold_transcript(events) if it.kind == "done")
    assert done.ok is True
    assert done.body == "Fixed."
    assert done.detail == "0pt + $0.01 · 45s · 1 tool call · 1 commit"


def test_the_receipt_spells_dollars_the_way_every_other_surface_does() -> None:
    """The done item renders spend through the one formatter, `~` mark included.

    A known under-estimate closed on `$0.2500` while the hub cell read `~$0.25`.
    """
    events = [
        {"type": "session.start", "ts": "2026-08-09T20:00:00+00:00", "user_task": "t"},
        {"type": "budget.update", "usd_total": 0.25, "usd_partial": True},
        {"type": "session.stop", "ts": "2026-08-09T20:01:00+00:00", "reason": "finish_session"},
    ]
    done = next(it for it in transcript.fold_transcript(events) if it.kind == "done")
    assert done.detail.startswith("0pt + ~$0.25 · ")


def test_the_receipt_carries_a_journaled_zero_and_an_unknown_one() -> None:
    """An execution whose journal says it spent nothing closed with no cost on its done line.

    One whose every call was unpriced closes on `$?`, never `$0`.
    """
    for partial, cost in ((False, "$0"), (True, "$?")):
        events = [
            {"type": "session.start", "ts": "2026-08-09T20:00:00+00:00", "user_task": "t"},
            {"type": "budget.update", "usd_total": 0.0, "usd_partial": partial},
            {
                "type": "session.stop",
                "ts": "2026-08-09T20:00:30+00:00",
                "reason": "provider_error",
                "verification": "unverified",
            },
        ]
        done = next(it for it in transcript.fold_transcript(events) if it.kind == "done")
        assert done.detail == f"0pt + {cost} · 30s · 0 tool calls · 0 commits"


def _account(used_percent: float) -> dict[str, object]:
    return {
        "provider": "chatgpt",
        "used_percent": used_percent,
        "resets_at": 1793606851.0,
        "windows": [
            {
                "name": "primary",
                "used_percent": used_percent,
                "window_minutes": 10080,
                "resets_at": 1793606851.0,
            }
        ],
        "credits_has": False,
        "credits_unlimited": False,
        "credits_balance": "",
    }


def test_a_plan_metered_execution_closes_on_its_points() -> None:
    """A plan run's done line read `$0`, against the `2pt` its listing row and Budget card show.

    A row written before the account record keys the points `plan_consumed` and the reading flat.
    """
    rows = (
        ({"usd_total": 0.0, "plan_consumed": 2.0, "plan_used_percent": 57.0}, "2pt + $0"),
        (
            {"usd_total": 0.0, "plan_observed_points": 3.0, "account": _account(58.0)},
            "3pt + $0",
        ),
        (
            {"usd_total": 0.0, "plan_observed_points": 0.0, "account": _account(95.0)},
            "0pt + $0",
        ),
        (
            {"usd_total": 0.03, "plan_observed_points": 1.0, "account": _account(58.0)},
            "1pt + $0.03",
        ),
        ({"usd_total": 0.0, "usd_partial": True, "plan_observed_points": 1.0}, "1pt + $?"),
    )
    for row, usage in rows:
        events = [
            {"type": "session.start", "ts": "2026-08-09T20:00:00+00:00", "user_task": "t"},
            {"type": "budget.update", **row},
            {"type": "session.stop", "ts": "2026-08-09T20:06:51+00:00", "reason": "finish_session"},
        ]
        done = next(it for it in transcript.fold_transcript(events) if it.kind == "done")
        assert done.detail == f"{usage} · 411s · 0 tool calls · 0 commits"


def test_a_done_item_without_a_budget_row_reads_nothing_spent() -> None:
    """A run that ended before its first model call closed with no figure, beside a `$0` row."""
    events = [
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a"}},
        {"type": "tool.result", "name": "read_file", "ok": True, "summary": "1 byte"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
    ]
    done = next(it for it in transcript.fold_transcript(events) if it.kind == "done")
    assert done.detail == "0pt + $0 · 1 tool call · 0 commits"


def test_tool_items_carry_bounded_previews() -> None:
    """A read shows its head and true line count, an edit its hunk, carried from the call side.

    An old journal without the fields folds to no tail.
    """
    events = [
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
        {
            "type": "tool.result",
            "name": "read_file",
            "ok": True,
            "summary": "961 bytes",
            "head_tail": "def f():\n    return 1",
            "lines_total": 961,
        },
        {
            "type": "tool.call",
            "name": "apply_edit",
            "args_preview": {
                "path": "a.py",
                "edits": [
                    {"old_string": "return 1", "new_string": "return 2"},
                    {"old_string": "x", "new_string": "y"},
                ],
            },
        },
        {"type": "tool.result", "name": "apply_edit", "ok": True, "summary": "ok"},
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "old.py"}},
        {"type": "tool.result", "name": "read_file", "ok": True, "summary": "12 bytes"},
    ]
    tools = [it for it in transcript.fold_transcript(events) if it.kind == "tool"]
    assert tools[0].tail == "def f():\n    return 1\n…(961 lines)"
    assert tools[1].tail == "- return 1\n+ return 2\n…(+1 more edit)"
    assert tools[2].tail == ""  # an old journal: no preview fields, no tail


def _read_tail(**fields: object) -> str:
    """Return the preview of a read whose result carries these fields."""
    events = [
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
        {"type": "tool.result", "name": "read_file", "ok": True, "summary": "ok", **fields},
    ]
    (tool,) = [it for it in transcript.fold_transcript(events) if it.kind == "tool"]
    return tool.tail


@pytest.mark.parametrize(
    ("content", "lines_total", "tail"),
    [
        pytest.param("a\nb\n", 2, "a\nb", id="whole"),
        pytest.param("a\n", 1, "a", id="one line"),
        pytest.param("a\n\n", 2, "a", id="a blank last line"),
        pytest.param("x" * 299, 1, "x" * 299, id="one line under the cap"),
        pytest.param("x" * 300, 1, "x" * 300 + "\n…(1 line)", id="one line at the cap"),
        pytest.param("x" * 400, 1, "x" * 300 + "\n…(1 line)", id="one line of 400 characters"),
        pytest.param("b\n", 20, "b\n…(20 lines)", id="a part of a longer file"),
        pytest.param(
            "1\n2\n3\n4\n5\n6\n7\n", 7, "1\n2\n3\n4\n5\n6\n…(7 lines)", id="a line past the preview"
        ),
    ],
)
def test_a_read_is_marked_as_cut_only_where_it_is(
    content: str, lines_total: int, tail: str
) -> None:
    """A two-line file shown whole ended in `…(2 lines)`, a one-line file in `…(1 lines)`."""
    read = results.ReadFileResult(content=content, size=len(content), lines_total=lines_total)
    assert _read_tail(**result_format.tool_result_fields("read_file", read)) == tail


def test_a_folders_listing_shows_its_count_and_no_preview() -> None:
    """A listing adds no field to its result's row, so no surface shows it as a file's text."""
    listing = results.ListingResult(entries=("a.py", "b/"), lines_total=2)
    assert result_format.tool_result_fields("read_file", listing) == {}
    result = {"type": "tool.result", "name": "read_file", "ok": True, "summary": listing.summary()}
    events = [{"type": "tool.call", "name": "read_file", "args_preview": {"path": "src"}}, result]
    (item,) = transcript.fold_transcript(events)
    assert (item.arg, item.detail, item.tail) == ("src", "2 entries", "")
    assert "2 entries" in log_line.format_log_line(result)


def test_a_read_of_a_journal_without_the_total_is_not_marked() -> None:
    assert _read_tail(head_tail="a\nb") == "a\nb"


def test_edit_preview_shows_the_changed_lines_only() -> None:
    """An append's re-emitted anchor lines are not shown twice as - and +."""
    events = [
        {
            "type": "tool.call",
            "name": "apply_edit",
            "args_preview": {
                "path": "calc.py",
                "edits": [
                    {
                        "old_string": "def sub(a, b):\n    return a - b\n",
                        "new_string": (
                            "def sub(a, b):\n    return a - b\n\n\n"
                            "def mul(a, b):\n    return a * b\n"
                        ),
                    }
                ],
            },
        },
        {"type": "tool.result", "name": "apply_edit", "ok": True, "summary": "ok"},
    ]
    (tool,) = [it for it in transcript.fold_transcript(events) if it.kind == "tool"]
    assert tool.tail == "+ def mul(a, b):\n+ return a * b"


def test_salient_arg_is_always_one_line() -> None:
    """The clip flattens whitespace so a multi-line arg value keeps the tool head on one line."""
    arg = transcript_text.salient_arg(
        {"_raw_arguments": '{"argv": [".venv/bin/python", "-c", "\nfrom x"]}'}
    )
    assert "\n" not in arg


def test_zero_commits_show_in_every_mode() -> None:
    """The done line counts commits even for asks and resumed plans."""
    ask = [
        {"type": "session.start", "mode": "ask", "user_task": "why?"},
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a"}},
        {"type": "tool.result", "name": "read_file", "ok": True, "summary": "1 byte"},
        {"type": "session.stop", "reason": "answered", "verification": "unverified"},
    ]
    done = next(it for it in transcript.fold_transcript(ask) if it.kind == "done")
    assert done.detail == "0pt + $0 · 1 tool call · 0 commits"
    run = [{**ask[0], "mode": "run"}, *ask[1:]]
    done = next(it for it in transcript.fold_transcript(run) if it.kind == "done")
    assert done.detail == "0pt + $0 · 1 tool call · 0 commits"
    resumed_plan = [
        {"type": "session.resume", "mode": "plan", "turn": 3},
        {"type": "session.stop", "reason": "finish_planning", "verification": "unverified"},
    ]
    done = next(it for it in transcript.fold_transcript(resumed_plan) if it.kind == "done")
    assert done.detail == "0pt + $0 · 0 tool calls · 0 commits"


@pytest.mark.parametrize("attempts", ["", " after 3 attempts"])
def test_the_end_line_names_a_provider_error_once(attempts: str) -> None:
    """The status and the sentence beside it both said `provider error`."""
    summary = f"provider error{attempts} at turn 1 (HTTP 503)"
    (done,) = transcript.fold_transcript(
        [{"type": "session.stop", "reason": "provider_error", "summary": summary}]
    )
    lines = transcript_style.item_lines(done, detail="collapsed")
    assert "".join(text for text, _style in lines[1]) == f"● failed · {summary}"


@pytest.mark.parametrize(
    ("status", "hint", "error", "expected"),
    [
        (400, "", 'HTTP 400: {"message":"no model"}', '(HTTP 400): {"message":"no model"}'),
        (
            401,
            ". Authentication failed.",
            'HTTP 401: {"message":"bad key"}',
            '(HTTP 401): {"message":"bad key"}. Authentication failed.',
        ),
        (403, ". No access.", "HTTP 403: Denied.", "(HTTP 403): Denied. No access."),
        # The status used for retries can differ from the one the endpoint returned.
        (402, ". No credits.", "HTTP 429: quota", "(HTTP 402). No credits. HTTP 429: quota"),
    ],
)
def test_a_provider_reply_never_follows_a_period_and_colon(
    status: int, hint: str, error: str, expected: str
) -> None:
    """The provider's JSON came after the hint, joined with `.:` and a repeated status."""
    done = transcript.fold_transcript(
        [
            {"type": "model.result", "actor": "worker", "ok": False, "error": error},
            {
                "type": "session.stop",
                "reason": "provider_error",
                "summary": f"provider error at turn 1 (HTTP {status}){hint}",
            },
        ]
    )[-1]
    assert done.body == f"provider error at turn 1 {expected}"


_DONE_LABELS = {
    "finish_session": "finished · unverified",
    "finish_planning": "planned",
    "answered": "answered",
    "silent_finish": "finished · no finish call",
    "went_quiet": "failed · went quiet",
    "reply_cut": "failed · reply cut",
    "budget_exhausted": "stopped · budget exhausted",
    "provider_error": "failed · provider error",
    "metric_plateau": "finished · metric plateau",
    "no_progress": "failed · no progress",
    "tool_error_stuck": "failed · tool error stuck",
    "verify_command_unexecutable": "failed · verify command unexecutable",
    "loop_guard_killed": "failed · loop guard killed",
    "interactive_stop": "stopped",
    "interrupted": "stopped",
    "crashed": "failed · crashed",
    "steer_abort": "stopped",
    "steer_exit": "stopped",
    "undone": "undone",
    "detached": "stopped",
    "plan_unreadable": "failed · plan unreadable",
    "max_turns": "stopped · max turns",
    "gate_stale": "finished · gate stale",
    "gate_red_at_base": "finished · gate red at base",
    "children_ranked": "finished · children ranked",
    "no_child_result": "failed · no child result",
    "no_child_passed": "failed · no child passed",
    "setup_command_failed": "failed · setup command failed",
    "sandbox_unavailable": "failed · sandbox unavailable",
}


def _merge_row(child: str, status: str = "merged") -> dict[str, Any]:
    """Return the journal row of a requested merge of `child`."""
    row = journal_operator.ParallelChildMerged(
        group="g", child=child, status=status, ref=f"refs/agent6/{child}", sha="a" * 40
    )
    return {"type": "parallel.child_merged", **row.model_dump(mode="json")}


def _return_row(*children: tuple[str, child_records.MergeStatus]) -> dict[str, Any]:
    """Return the journal row of a dispatch whose children ended with these merges."""
    end = child_records.ChildEnd("finished", ref="refs/agent6/kid", commits=3)
    row = journal_operator.ParallelReturned(
        group="g",
        children=[
            dataclasses.asdict(
                child_records.ReturnedChild(child, end, child_records.ChildMerge(status))
            )
            for child, status in children
        ],
    )
    return {"type": "parallel.returned", **row.model_dump(mode="json")}


def test_the_end_line_counts_the_children_merged_into_the_branch() -> None:
    """A run whose branch held a child's work ended on `0 commits`."""
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    commit = {"type": "diff.updated", "patch": "@@ -0,0 +1 @@\n+x\n", "sha": "b" * 40}
    stop = {"type": "session.stop", "reason": "finish_session"}
    # A requested merge counts, a second merge of one child and one that conflicted do not.
    merges = [_merge_row("kid"), _merge_row("kid"), _merge_row("clash", "conflict")]
    returned = _return_row(("other", "merged"), ("kid", "merged"), ("clash", "conflict"))
    cases: list[tuple[list[dict[str, Any]], str]] = [
        ([], "0 commits"),
        ([_merge_row("kid")], "0 commits + 1 merged child"),
        ([commit, *merges, returned], "1 commit + 2 merged children"),
        ([returned, {"type": "session.resume", "mode": "run"}, commit], "1 commit"),
    ]
    for rows, words in cases:
        done = transcript.fold_transcript([start, *rows, stop])[-1]
        assert done.detail.rpartition(" · ")[2] == words


def test_every_stop_reason_has_a_done_line_label() -> None:
    """The done marker's label for every end reason, with a new reason extending the table.

    Green harness ends keep their own label without a finish_session call.
    """
    from typing import get_args

    from agent6.harness import loop_snapshot

    assert set(_DONE_LABELS) == set(get_args(loop_snapshot.SessionEndReason))
    for reason, label in _DONE_LABELS.items():
        verification = (
            "passed"
            if reason in ("silent_finish", "metric_plateau", "children_ranked")
            else "unverified"
        )
        done = next(
            it
            for it in transcript.fold_transcript(
                [{"type": "session.stop", "reason": reason, "verification": verification}]
            )
            if it.kind == "done"
        )
        assert done.name == label, reason


def test_a_resumed_executions_receipt_is_its_own() -> None:
    """The done item of a resumed execution carries that execution's wall clock and counts.

    The first execution's 45 s, tool and commit do not ride on a 3 s execution that did nothing.
    """
    events = [
        {"type": "session.start", "ts": "2026-08-09T20:00:00+00:00", "user_task": "t"},
        {"type": "tool.call", "name": "apply_edit", "args_preview": {"path": "a.py"}},
        {"type": "tool.result", "name": "apply_edit", "ok": True, "summary": "ok"},
        {"type": "checkpoint.committed", "sha": "abc123", "subject": "first"},
        {"type": "diff.updated", "sha": "abc123", "patch": "@@ -0,0 +1 @@\n+x\n"},
        {"type": "budget.update", "usd_total": 0.01},
        {"type": "session.stop", "ts": "2026-08-09T20:00:45+00:00", "reason": "stopped"},
        {"type": "session.resume", "ts": "2026-08-09T20:10:00+00:00", "user_task": "t"},
        {"type": "budget.update", "usd_total": 0.002},
        {"type": "tool.call", "name": "finish_session", "args_preview": {"summary": "Done."}},
        {
            "type": "session.stop",
            "ts": "2026-08-09T20:10:03+00:00",
            "reason": "finish_session",
            "verification": "passed",
        },
    ]
    dones = [it for it in transcript.fold_transcript(events) if it.kind == "done"]
    assert dones[-1].detail == "0pt + $0.0020 · 3s · 0 tool calls · 0 commits"


def test_a_resumed_execution_that_stops_before_spending_has_no_stale_cost() -> None:
    """A zero-call resumed execution never presents its prior execution's cost as spend.

    It can honor a queued stop before its first provider call, so no budget.update resets the
    receipt: it reads `$0`, as its execution spent nothing.
    """
    events = [
        {"type": "session.start", "ts": "2026-08-09T20:00:00+00:00", "mode": "run"},
        {"type": "budget.update", "usd_total": 0.01},
        {
            "type": "session.stop",
            "ts": "2026-08-09T20:00:45+00:00",
            "reason": "steer_abort",
            "verification": "unverified",
        },
        {"type": "session.resume", "ts": "2026-08-09T20:10:00+00:00", "mode": "run"},
        {
            "type": "session.stop",
            "ts": "2026-08-09T20:10:01+00:00",
            "reason": "steer_abort",
            "verification": "unverified",
        },
    ]
    dones = [it for it in transcript.fold_transcript(events) if it.kind == "done"]
    assert dones[-1].detail == "0pt + $0 · 1s · 0 tool calls · 0 commits"


def test_a_tool_call_is_in_flight_until_its_result_settles_it() -> None:
    """The fold yields a call as soon as it is seen, then its settled twin supersedes it.

    `ok=None` reads "running" on every surface; the batch form keeps one item per call.
    """
    from agent6.viewmodel import transcript

    call = {"type": "tool.call", "name": "run_command", "args_preview": {"argv": ["sleep", "60"]}}
    result = {"type": "tool.result", "name": "run_command", "ok": True, "summary": "exit 0"}
    fold = transcript.TranscriptFold()
    (pending,) = fold.feed({**call, "call_id": 7})
    assert (pending.kind, pending.name, pending.arg) == ("tool", "run_command", "sleep 60")
    assert pending.ok is None and pending.call_id == "7"
    (settled,) = fold.feed({**result, "call_id": 7})
    assert settled.call_id == "7" and settled.ok is True and settled.detail == "exit 0"
    # Batch order is stream order: the settled item lands where the stream is
    # when the result arrives, after anything that landed during the call.
    aside = {"type": "btw.answered", "block": "--- btw: why\nbecause"}
    items = transcript.fold_transcript([{**call, "call_id": 7}, aside, {**result, "call_id": 7}])
    assert [(i.kind, i.ok) for i in items] == [("marker", None), ("tool", True)]


def test_an_approval_prompt_marks_the_call_it_gates_as_awaiting() -> None:
    """A gated call reads as waiting while its prompt is open, and as running once answered.

    tool.call is journaled before the approval gate, so the call is in flight the whole time.
    """
    from agent6.viewmodel import transcript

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
    fold = transcript.TranscriptFold()
    fold.feed(call)
    (waiting,) = fold.feed(prompt)
    assert (waiting.ok, waiting.call_id, waiting.detail) == (None, "1", "awaiting approval")
    (running,) = fold.feed(answer)
    assert (running.ok, running.call_id, running.detail) == (None, "1", "")
    (item,) = transcript.fold_transcript([call, prompt])
    assert item.detail == "awaiting approval"
    events = [{"type": "session.start", "user_task": "list"}, call, prompt]
    assert "[awaiting approval] run_command ls" in transcript.restate(events)
    assert (
        transcript.fold_transcript([prompt]) == []
    )  # a prompt gating no call (a pre-run confirmation)


def test_a_prompt_marks_the_call_it_names_not_the_newest_in_flight() -> None:
    """With two calls in flight, only the call the prompt names waits, and the answer releases it.

    A prompt naming no call (an id-less journal, a harness-run verify) marks nothing.
    """
    from agent6.viewmodel import transcript

    gated = {
        "type": "tool.call",
        "name": "run_command",
        "args_preview": {"argv": ["ls"]},
        "call_id": 1,
    }
    newest = {"type": "tool.call", "name": "read_file", "args_preview": {"path": "x"}, "call_id": 2}
    prompt = {"type": "approval.prompt", "id": "approval-1", "prompt": "Allow", "call_id": 1}
    answer = {"type": "approval.answer", "id": "approval-1", "approved": True}
    fold = transcript.TranscriptFold()
    fold.feed(gated)
    fold.feed(newest)
    (waiting,) = fold.feed(prompt)
    assert (waiting.name, waiting.call_id) == ("run_command", "1")
    assert waiting.detail == "awaiting approval"
    (running,) = fold.feed(answer)
    assert (running.name, running.call_id, running.detail) == ("run_command", "1", "")
    items = transcript.fold_transcript([gated, newest, prompt])
    assert {i.call_id: i.detail for i in items} == {"1": "awaiting approval", "2": ""}
    unnamed = {"type": "approval.prompt", "id": "approval-2", "prompt": "Allow"}
    (item,) = transcript.fold_transcript([gated, unnamed])
    assert item.detail == ""


def test_a_question_prompt_marks_the_ask_user_call_as_awaiting() -> None:
    """An ask_user call reads as waiting while the operator answers, like an approval."""
    from agent6.viewmodel import transcript

    call = {
        "type": "tool.call",
        "name": "ask_user",
        "args_preview": {"questions": ["which?"]},
        "call_id": 1,
    }
    prompt = {
        "type": "question.prompt",
        "id": "question-1",
        "questions": ["which?"],
        "call_id": 1,
    }
    answer = {"type": "question.answer", "id": "question-1", "answers": ["a"]}
    fold = transcript.TranscriptFold()
    fold.feed(call)
    (waiting,) = fold.feed(prompt)
    assert (waiting.ok, waiting.call_id, waiting.detail) == (None, "1", "awaiting answer")
    (running,) = fold.feed(answer)
    assert (running.ok, running.call_id, running.detail) == (None, "1", "")
    (item,) = transcript.fold_transcript([call, prompt])
    assert item.detail == "awaiting answer"
    events = [{"type": "session.start", "user_task": "pick"}, call, prompt]
    assert "[awaiting answer] ask_user" in transcript.restate(events)
    assert (
        transcript.fold_transcript([prompt]) == []
    )  # a question gating no call (a machine's own ask)


def _asked(*answers: str, summary: str, unseen: bool = False) -> list[dict[str, Any]]:
    """Return the rows of an `ask_user` call that waited for these answers."""
    questions: list[dict[str, Any]] = [
        {"question": f"q{n}?", "options": []} for n in range(len(answers))
    ]
    answer = journal_operator.QuestionAnswer(
        id="question-1", answers=answers, source="frontend", unseen=unseen
    )
    name = {"name": "ask_user", "call_id": 1}
    return [
        {"type": "tool.call", **name, "args_preview": {"questions": questions}},
        {"type": "question.prompt", "id": "question-1", "questions": questions, "call_id": 1},
        {"type": "question.answer", **answer.model_dump(mode="json")},
        {"type": "tool.result", **name, "ok": True, "summary": summary},
    ]


def test_an_answered_question_shows_its_answers_on_every_surface() -> None:
    """The settled call said `2/3 answered`, so nobody could read back what was decided."""
    rows = _asked("raise KeyError, not None", "", "tabs", summary="2/3 answered")
    (item,) = transcript.fold_transcript(rows)
    assert item.detail == "2/3 answered"
    lines = ["1. raise KeyError, not None", "2. (no answer)", "3. tabs"]
    assert item.tail.splitlines() == lines
    console = io.StringIO()
    view = console_render.ConsoleView(console, color=False)
    for row in rows:
        view.feed(row)
    (entry,) = web_model.conversation_items(rows)
    (call,) = acp_updates.updates_for(item)
    assert isinstance(call, acp_model.ToolCallUpdate)
    web = "\n".join("".join(text for text, _style in line) for line in entry["lines"])
    for shown in (console.getvalue(), web, call.text):
        assert all(line in shown for line in lines)
    # Nobody answered: the call says so, and there is no answer to list.
    (item,) = transcript.fold_transcript(_asked("", summary="unanswered", unseen=True))
    assert (item.detail, item.tail) == ("unanswered", "")


def test_an_answer_is_escaped_in_a_terminal_view() -> None:
    """An answer is typed or pasted text: a bidi override in it would reorder the line."""
    fold = transcript.TranscriptFold(escape_questions=True)
    rows = _asked("p\u202eg", summary="1/1 answered")
    item = [item for row in rows for item in fold.feed(row)][-1]
    assert item.tail == r"1. p\u202eg"


def test_a_dead_workers_open_call_settles_for_a_reader_that_knows() -> None:
    """A worker killed without a session.stop leaves its last call open; the prober settles it."""
    events = [
        {"type": "session.start", "user_task": "x"},
        {"type": "tool.call", "name": "run_command", "args_preview": {"argv": ["sleep", "60"]}},
    ]
    (_headline, item) = transcript.fold_transcript(events)
    assert item.ok is None
    (headline, item) = transcript.fold_transcript(events, worker_dead=True)
    assert headline.kind == "task"
    assert item.ok is False and item.detail == "no result (the execution died)"
    assert "[FAILED] run_command sleep 60: no result (the execution died)" in transcript.restate(
        events, worker_dead=True
    )


def test_a_second_id_less_call_under_one_name_supersedes_the_first() -> None:
    """A journal with no call ids pairs by name without orphaning a repeated name in flight."""
    events = [
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "a.py"}},
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "b.py"}},
        {"type": "tool.result", "name": "read_file", "ok": True, "summary": "b bytes"},
    ]
    assert [(i.arg, i.ok, i.detail) for i in transcript.fold_transcript(events)] == [
        ("a.py", False, "no result (superseded)"),
        ("b.py", True, "b bytes"),
    ]


def test_a_execution_boundary_settles_a_call_that_never_returned() -> None:
    """A call still open at session.stop or the next execution's start settles as not returned."""
    call: dict[str, Any] = {
        "type": "tool.call",
        "name": "run_verify_command",
        "args_preview": {},
        "call_id": 3,
    }
    items = transcript.fold_transcript([call, {"type": "session.stop", "reason": "crashed"}])
    assert [i.kind for i in items] == ["tool", "done"]
    assert items[0].ok is False and items[0].call_id == "3" and "no result" in items[0].detail
    items = transcript.fold_transcript([call, {"type": "session.resume"}])
    assert [(i.kind, i.ok) for i in items] == [("tool", False)]


def test_restate_names_a_call_still_running() -> None:
    events = [
        {"type": "session.start", "user_task": "wait a bit"},
        {"type": "tool.call", "name": "run_command", "args_preview": {"argv": ["sleep", "60"]}},
    ]
    assert "[running] run_command sleep 60" in transcript.restate(events)


def test_clear_event_folds_to_one_marker() -> None:
    row: dict[str, Any] = {
        "type": "compact.cleared",
        "reason": "operator",
        "task_id": "",
        "dropped_messages": 41,
        "dropped_chars": 183220,
        "kept_messages": 2,
    }
    (marker,) = transcript.fold_transcript([row])
    assert marker.kind == "marker"
    assert marker.body == (
        "context cleared: 41 messages dropped; kept the task, 2 messages. The session continues."
    )
    assert marker.body in log_line.format_log_line(row)
    state = viewmodel_state.apply_event(
        viewmodel_state.initial_state(), {"type": "compact.restored", "elided": 4, "gists": 2}
    )
    assert (state.compact_elided, state.compact_gists_live) == (4, 2)
    state = viewmodel_state.apply_event(state, row)
    assert (state.compact_elided, state.compact_gists_live) == (0, 0)
    usage = cache_usage.CacheUsageFold()
    usage.observe(row)
    usage.observe({"type": "model.call", "actor": "worker", "model_call_id": "next"})
    assert usage.after == {"next"}


def test_compaction_renders_as_markers_on_the_conversation() -> None:
    """Every `compact.*` event produces a conversation item.

    The surfaces showed nothing when tier 2 replaced the history, the summarizer failed, or a
    promised `/compact` was refused; only the log pane said so.
    """
    items = transcript.fold_transcript(
        [
            {"type": "compact.requested", "focus": "the parser"},
            {"type": "compact.refused", "reason": "too little history to summarize"},
            {"type": "compact.requested", "focus": ""},
            {
                "type": "compact.summarize.done",
                "summary_chars": 1200,
                "summary": "...",
                "kept_messages": 3,
            },
            {"type": "compact.summarize.failed", "error": "429 rate limited"},
            {"type": "compact.cold_start", "message": "Cold start: route changed."},
        ]
    )
    assert [it.kind for it in items] == ["marker"] * 6
    assert items[0].body == "compaction requested: the parser"
    assert items[1].body == "compaction refused: too little history to summarize"
    assert items[2].body == "compaction requested"
    assert items[3].body == "context compacted: 1,200-char summary, 3 recent messages kept verbatim"
    assert items[4].body == "compaction failed: 429 rate limited"
    assert items[5].body == "Cold start: route changed."


def test_parallel_compared_renders_the_ranking() -> None:
    """A group's auto-compare marker lists the candidates best first and names the judge."""
    (item,) = transcript.fold_transcript(
        [
            {
                "type": "parallel.compared",
                "group": "fan",
                "ranked_by": "judge",
                "rationale": "The first candidate covers the edge case.",
                "ranking": [
                    {"session_id": "fan-l2", "verify": "passed", "cost_usd": 0.05},
                    {"session_id": "fan-l1", "verify": "failed", "cost_usd": 0.07},
                    # A child on a subscription plan: the listings' cell rides the event.
                    {"session_id": "fan-l3", "verify": "passed", "cost_usd": 0.0, "cost": "1pt"},
                ],
            }
        ]
    )
    assert item.kind == "marker"
    assert "compared group fan: 3 candidates, ranked by judge" in item.body
    assert "1. fan-l2  passed  $0.05" in item.body
    assert "2. fan-l1  failed  $0.07" in item.body
    assert "3. fan-l3  passed  1pt" in item.body
    assert "judge: The first candidate covers the edge case." in item.body


def test_parallel_dispatched_counts_children_when_the_event_carries_them() -> None:
    """A group names its children, the count every listing shows.

    The task count alone said "dispatched 1 parallel task" over two children.
    """
    (item,) = transcript.fold_transcript(
        [{"type": "parallel.dispatched", "group": "fan", "child_count": 2, "tasks": ["t"]}]
    )
    assert "dispatched 2 children (group fan)" in item.body
    (item,) = transcript.fold_transcript(
        [{"type": "parallel.dispatched", "group": "p1", "child_count": 3, "tasks": ["a", "b"]}]
    )
    assert "dispatched 3 children for 2 tasks (group p1)" in item.body


def test_a_live_dispatch_marker_names_its_tasks(tmp_path: pathlib.Path) -> None:
    """The console's marker lists the tasks of a dispatch the sink hands its listeners.

    A listener row that held `tasks` as a tuple named none.
    """
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    rows: list[dict[str, Any]] = []
    sink.subscribe(rows.append)
    sink.emit(
        journal_operator.ParallelDispatched(
            group="p1", child_count=2, tasks=["fix it", "add tests"]
        )
    )
    (item,) = transcript.fold_transcript(rows)
    assert item.body.splitlines()[1:] == ["• fix it", "• add tests"]


def test_a_live_ranking_marker_lists_its_candidates(tmp_path: pathlib.Path) -> None:
    """The console's marker lists the candidates of a ranking the sink hands its listeners.

    A listener row that held `ranking` as a tuple listed none.
    """
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    rows: list[dict[str, Any]] = []
    sink.subscribe(rows.append)
    candidate = {"session_id": "fan-l2", "verify": "passed", "cost_usd": 0.05, "cost": "$0.05"}
    sink.emit(
        journal_operator.ParallelCompared(
            group="fan",
            ranked_by="judge",
            rationale="",
            ranking=[candidate],
            judge_cost_usd=0.01,
            judge_cost_partial=False,
        )
    )
    (item,) = transcript.fold_transcript(rows)
    assert item.body.splitlines()[1:] == ["1. fan-l2  passed  $0.05"]


def test_parallel_returned_renders_a_failed_children_reason() -> None:
    """A failed child's event distinguishes a failed start, a crash and no result."""
    (item,) = transcript.fold_transcript(
        [
            {
                "type": "parallel.returned",
                "group": "run-p1",
                "children": [
                    {
                        "session_id": "run-p1-l1",
                        "end": {
                            "status": "failed",
                            "error": "no result (stale)",
                            "ref": "agent6/run-p1-l1",
                            "commits": 1,
                        },
                        "merge": {"status": "retained"},
                    }
                ],
            }
        ]
    )
    assert "failed  run-p1-l1  agent6/run-p1-l1  1 commit  no result (stale)" in item.body


def test_the_end_label_reads_the_gate_the_model_ran_and_a_stranded_finish() -> None:
    """The transcript's end label agrees with the listing's status word.

    A gate run as a tool call consumed the verdict with its result, so a finish over it read
    `unverified` for `gate timed out`; a stranded finish read `passed` for `passed · not
    committed`.
    """
    items = transcript.fold_transcript(
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "tool.call", "name": "run_verify_command", "args_preview": {}, "call_id": 1},
            {
                "type": "verify.end",
                "exit_code": 124,
                "outcome": "timed_out",
                "timeout_s": 60,
                "duration_s": 60.0,
            },
            {"type": "tool.result", "name": "run_verify_command", "ok": False, "call_id": 1},
            {"type": "session.stop", "reason": "finish_session", "verification": "unverified"},
        ]
    )
    assert [i.name for i in items if i.kind == "done"] == ["finished · gate timed out"]
    # The stranded fact is journaled after the end: the end line is out, so it gets a line.
    items = transcript.fold_transcript(
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
            {"type": "session.stranded"},
        ]
    )
    assert [(i.kind, i.name or i.body) for i in items[-2:]] == [
        ("done", "passed"),
        ("marker", "no commit: the edits sit uncommitted (not committed)"),
    ]


def test_the_end_item_carries_its_reason() -> None:
    """The `done` item names the end reason, so a surface knows whose sentence its body is."""
    from agent6.viewmodel import transcript

    fold = transcript.TranscriptFold()
    end = {"type": "session.stop", "reason": "budget_exhausted", "summary": "budget exhausted"}
    items = fold.feed({**end, "last_turn": 3, "verification": "unverified"})
    assert items[-1].kind == "done" and items[-1].arg == "budget_exhausted"


def test_a_bad_options_field_keeps_the_queued_questions_in_both_folds() -> None:
    event = {
        "type": "question.prompt",
        "id": "q1",
        "wait": False,
        "questions": [
            {"question": "Where?", "options": 1},
            {"question": "When?", "options": ["now", "later"]},
        ],
    }
    (prompt,) = viewmodel_state.fold_session([event]).questions
    assert [(q.question, q.options) for q in prompt.questions] == [
        ("Where?", ()),
        ("When?", ("now", "later")),
    ]
    (marker,) = transcript.fold_transcript([event])
    assert marker.body == "q1 queued: Where?; When? (options: now, later)"


def test_a_queued_question_and_its_late_answer_read_as_markers() -> None:
    """A queued question gates no call: the transcript names it, and names its answer later."""
    from agent6.viewmodel import transcript

    call = {
        "type": "tool.call",
        "name": "ask_user",
        "args_preview": {"questions": ["which?"]},
        "call_id": 1,
    }
    queued = {
        "type": "question.prompt",
        "id": "question-1",
        "questions": [{"question": "Which DB?", "options": ["pg", "sqlite"]}],
        "call_id": 1,
        "wait": False,
    }
    result = {
        "type": "tool.result",
        "name": "ask_user",
        "call_id": 1,
        "ok": True,
        "summary": "queued",
    }
    late = {"type": "question.answer", "id": "question-1", "answers": ["pg"], "source": "late"}
    fold = transcript.TranscriptFold()
    fold.feed(call)
    (marker,) = fold.feed(queued)
    assert (marker.kind, marker.body) == (
        "marker",
        "question-1 queued: Which DB? (options: pg, sqlite)",
    )
    (settled,) = fold.feed(result)
    assert (settled.detail, settled.ok) == ("queued", True)  # the call never read as awaiting
    (answered,) = fold.feed(late)
    assert (answered.kind, answered.body) == ("marker", "question-1 answered: pg")


def test_media_result_renders_metadata_on_shared_and_acp_surfaces() -> None:
    """The journal carries metadata and every shared renderer shows the same media label."""
    from agent6 import kinds
    from agent6.tools import result_format, results
    from agent6.ui.acp import updates
    from agent6.viewmodel import transcript_style

    result = results.ReadMediaResult(kinds.MediaAttachment(b"x" * 2048, "image/png", "page.png"))
    tails = result_format.tool_result_fields("read_file", result)
    assert tails["attachment"] == result.media.metadata()
    events = [
        {"type": "tool.call", "name": "read_file", "args_preview": {"path": "page.png"}},
        {
            "type": "tool.result",
            "name": "read_file",
            "ok": True,
            "summary": result.summary(),
            **tails,
        },
    ]
    item = transcript.fold_transcript(events)[0]
    assert item.tail == "image: page.png, 2 KiB"
    rendered = "".join(
        text for line in transcript_style.item_lines(item, detail="expanded") for text, _ in line
    )
    assert "image: page.png, 2 KiB" in rendered
    assert "image: page.png, 2 KiB" in str(updates._tool_content(item))


def test_child_activity_names_the_child_and_the_merge_result() -> None:
    """A refused finish, steer, continuation and explicit merge remain in the conversation."""
    actions = [
        {
            "type": "parallel.child_activity",
            "child": "c",
            "activity": "steered",
            "detail": "inspect the diff",
        },
        {"type": "steer.parent", "text": "inspect the diff"},
        {"type": "finish.refused.children", "trigger": "finish_session", "children": ["a", "c"]},
        {"type": "parallel.child_continued", "child": "c", "sequence": 2},
        {
            "type": "parallel.child_merged",
            "child": "c",
            "status": "merged",
            "sha": "123456789012345",
        },
        {
            "type": "parallel.child_merged",
            "child": "c",
            "status": "conflict",
            "ref": "agent6/c",
            "conflicts": ["a.py"],
        },
    ]
    assert [i.body for i in transcript.fold_transcript(actions)] == [
        "child c steered: inspect the diff",
        "parent: inspect the diff",
        "finish_session refused: pending children: a, c",
        "child c continued (2)",
        "child c merged into parent chain at 123456789012",
        "child c not merged (agent6/c): merge conflict in a.py",
    ]


def test_an_unknown_child_merge_outcome_is_not_reported_as_a_failure() -> None:
    """An unsupported result does not establish whether the child merged."""
    (item,) = transcript.fold_transcript(
        [{"type": "parallel.child_merged", "child": "c", "status": "other", "sha": "abc"}]
    )
    assert item.body == "child c: unsupported merge outcome 'other'"


_CLOSING = "The parser is fine; nothing to change."
_MORE = {"type": "model.result", "text": "One more thing."}
_NUDGE = {"type": "nudge.went_quiet", "turn": 1, "nudges_used": 1, "nudges_max": 4}


@pytest.mark.parametrize(
    ("reason", "summary", "between", "said"),
    [
        ("silent_finish", _CLOSING, [], True),
        ("silent_finish", f" {_CLOSING}\n", [], True),
        ("answered", _CLOSING, [], True),
        ("finish_session", _CLOSING, [], True),
        ("answered", f"{_CLOSING} See calc.py.", [], False),
        ("silent_finish", f"{_CLOSING}\n\nOpen tasks: 2", [], False),
        ("provider_error", "provider error at turn 2 (HTTP 401)", [], False),
        ("silent_finish", _CLOSING, [_MORE], False),
        # The end after a reply that was cut off joins both texts.
        ("answered", f"{_CLOSING}\n\nOne more thing.", [_NUDGE, _MORE], True),
        ("answered", f"{_CLOSING}\n\nOne more thing.\n\nOne more thing.", [_MORE, _MORE], True),
        ("answered", f"{_CLOSING}\n\nAnother.\n\nOne more thing.", [_MORE], False),
        ("finish_session", _CLOSING, [{"type": "session.resume", "mode": "run"}], False),
        ("finish_session", "", [], False),
    ],
)
def test_an_end_line_leaves_out_the_sentence_the_last_text_already_shows(
    reason: str, summary: str, between: list[dict[str, Any]], said: bool
) -> None:
    """`● finished · no finish call` repeated the model's own words right under them."""
    events: list[dict[str, Any]] = [
        {"type": "session.start", "mode": "run", "user_task": "Is the parser fine?"},
        {"type": "model.result", "text": _CLOSING},
        *between,
        {"type": "session.stop", "reason": reason, "summary": summary},
    ]
    done = transcript.fold_transcript(events)[-1]
    assert (done.body, done.said) == (summary.strip(), said)
    shown = "\n".join(
        "".join(text for text, _style in line)
        for line in transcript_style.item_lines(done, detail="expanded")
    )
    assert (summary.strip().splitlines()[-1] in shown if summary else True) is not said
    assert (_CLOSING in transcript.restate(events).split(_CLOSING, 1)[1]) is (
        not said and _CLOSING in summary
    )


@pytest.mark.parametrize("capture", ["metadata", "content"])
def test_mcp_images_leave_only_a_summary_on_session_surfaces(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    capture: str,
) -> None:
    """Only the conversation and tool row show the journal's image labels."""
    import json

    from agent6 import paths
    from agent6.ui.cli import entry
    from agent6.ui.telemetry import export
    from agent6.viewmodel import wire
    from tests import harness_env
    from tests.unit import test_mcp_images as images
    from tests.unit import test_sessions_show_group, test_telemetry_export, test_telemetry_fold

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)
    test_sessions_show_group._session(root, "camera", {"user_task": "look"})
    session = paths.state_dir(root) / "sessions" / "runs" / "camera"
    sink = event_log.EventSink(session / "logs.jsonl")
    start, stop = sink.path.read_text().splitlines()
    sink.path.write_text("")
    with images.peer_dispatch(root, images.pair(), sink) as dispatcher:
        dispatcher.dispatch(
            images.NAME, {"path": "argument.txt"}, mcp=harness_env.mcp_offer(dispatcher)
        )
    rows = [json.loads(row) for row in sink.path.read_text().splitlines()]
    ts = test_telemetry_fold._ts
    test_telemetry_export._write_session(
        root,
        "camera",
        [
            {**json.loads(start), "ts": ts(0), "execution_id": "e"},
            *rows,
            {**json.loads(stop), "ts": ts(10), "execution_id": "e"},
        ],
    )
    summary = "[image/png, 67 bytes] [image/jpeg, 28 bytes]"
    result = rows[-1]
    assert result["type"] == "tool.result" and result["ok"] and result["summary"] == summary
    assert "attachment" not in result and "head_tail" not in result
    assert transcript.fold_transcript(rows)[0].detail == summary
    snap = wire.session_snapshot(session)
    assert snap["tool_calls"][0]["result_summary"] == summary
    assert entry.main(["sessions", "show", "camera"]) == 0
    plain = capsys.readouterr().out
    assert entry.main(["sessions", "show", "camera", "--json"]) == 0
    status = capsys.readouterr().out
    assert json.loads(status)["stop_reason"] == "finish_session"
    assert summary not in plain + status and "tool_calls" not in json.loads(status)
    collector = test_telemetry_export._Collector()
    export.export(root, test_telemetry_export._config(capture=capture), post=collector.post)
    sent = json.dumps(collector.requests)
    assert images.NAME in sent and summary not in sent
    assert ("argument.txt" in sent) == (capture == "content")
    records = (plain + status + sent + json.dumps(snap)).encode() + b"".join(
        f.read_bytes() for f in session.rglob("*") if f.is_file()
    )
    images.check_records(records)
    assert b"safe text" not in records and b"data:image" not in records
