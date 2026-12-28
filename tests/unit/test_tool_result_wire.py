# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""FROZEN model-facing wire: the bytes each tool handler serializes to the LLM.

The loop JSON-dumps a dispatched tool's result verbatim into the tool_result
the model reads (harness/loop_tools.py). That JSON -- keys, key ORDER (dicts
preserve insertion order), and value formats -- is frozen LLM I/O: a drift
silently changes every model's tool feedback. This pins a representative
handler from each family, including the optional-field, score-append, preview,
and error shapes. ``dispatch`` returns a typed ``ToolResult`` whose ``to_wire()``
gives the model-facing bytes this file compares.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import pathlib
from collections.abc import Callable
from typing import Any
from unittest import mock

import pytest

from agent6 import directive, kinds
from agent6.config import model as config_model
from agent6.graph import curator, models
from agent6.harness import nudges, result_fit, tool_effects
from agent6.sandbox import jail_session
from agent6.sessions import layout
from agent6.tools import (
    background,
    child_tools,
    dispatch,
    operator_prompts,
    result_format,
    results,
    tool_errors,
)

_VALID_TOML = """
[agent6]
config_version = 1
[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
prompt_caching = true
[models.worker]
model = "anthropic/x"
[models.reviewer]
model = "anthropic/x"
[sandbox]
isolation = "auto"
network = "host"
run_commands = "allow"
protect_git = "on"
[git]
dirty_tree = "ask"
branch_per_run = true
[harness]
verify.command = ["true"]
[budget]
max_tokens_fallback = 2000000
"""


def _config(tmp_path: pathlib.Path, *, extra: str = "") -> config_model.Config:
    p = tmp_path / "agent6.toml"
    p.write_text(_VALID_TOML + extra, encoding="utf-8")
    return config_model.load_config(p)


def _wire(result: object) -> dict[str, Any]:
    """Return the model-facing bytes of a dispatch result."""
    to_wire = getattr(result, "to_wire", None)
    return to_wire() if callable(to_wire) else result  # pyrefly: ignore[bad-return]


def _dumps(result: object) -> str:
    return json.dumps(_wire(result), ensure_ascii=False)


def test_mcp_tool_search_returns_names_without_definitions() -> None:
    """A result says whether matches remain, never sending a schema twice."""
    result = results.MCPSearchResult(("mcp__docs__lookup",), more=False)
    assert _dumps(result) == '{"loaded": ["mcp__docs__lookup"], "more": false}'
    assert _dumps(results.MCPSearchResult((), more=False)) == '{"loaded": [], "more": false}'


@pytest.mark.parametrize("running", [False, True])
def test_background_roster_keeps_one_line_per_job(running: bool) -> None:
    result = results.BackgroundRosterResult(shells=("[bg1] running: sleep 60",), running=running)
    assert _dumps(result) == '{"shells": ["[bg1] running: sleep 60"]}'
    assert result.summary() == "[bg1] running: sleep 60"
    assert results.BackgroundRosterResult(shells=(), running=running).to_wire() == {"shells": []}
    children = results.BackgroundRosterResult(shells=(), children=("[run-p1-l1] running: t",))
    assert children.to_wire() == {"shells": [], "children": ["[run-p1-l1] running: t"]}


def test_wire_read_background_child(tmp_path: pathlib.Path) -> None:
    """A selected attempt returns its measured facts apart from its transcript."""
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        session_dir=tmp_path / "parent",
        config=_config(tmp_path, extra="\n[harness.parallel]\ntool = true\n"),
    )
    children = mock.Mock(spec=child_tools.Children)
    children.roster.return_value = (
        child_tools.ChildLine("parent-p1-l2", 2, "stopped", "write tests", False, True, 3),
    )
    d.children = children
    result = d.dispatch("read_background", {"id": "parent-p1-l2", "wait_s": 0})
    assert _dumps(result) == (
        '{"id": "parent-p1-l2", "attempt": 2, "state": "stopped", "task": "write tests",'
        ' "running": false, "mergeable": true, "commits": 3, "output": "(no transcript yet)"}'
    )
    assert result.summary() == (
        "[parent-p1-l2] attempt 2 · stopped · 3 commits beyond start: write tests"
    )


# --- content access family ---------------------------------------------------


def test_wire_read_file_full(tmp_path: pathlib.Path) -> None:
    (tmp_path / "hello.txt").write_text("hi", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    assert _dumps(d.dispatch("read_file", {"path": "hello.txt"})) == (
        '{"content": "hi", "size": 2, "lines_total": 1}'
    )


def test_wire_read_file_slice(tmp_path: pathlib.Path) -> None:
    (tmp_path / "abc.txt").write_text("a\nb\nc\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    out = d.dispatch("read_file", {"path": "abc.txt", "start_line": 2, "limit": 1})
    assert _dumps(out) == (
        '{"content": "b\\n", "size": 2, "lines_total": 3, "start_line": 2, "lines_returned": 1}'
    )


def test_wire_read_file_full_agrees_with_slice_on_lines_total(tmp_path: pathlib.Path) -> None:
    """Full and partial reads of one file report the same lines_total, the splitlines count.

    The newline-count-plus-one heuristic overshot every newline-terminated file.
    """
    (tmp_path / "abc.txt").write_text("a\nb\nc\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    assert _dumps(d.dispatch("read_file", {"path": "abc.txt"})) == (
        '{"content": "a\\nb\\nc\\n", "size": 6, "lines_total": 3}'
    )


def test_wire_read_file_start_past_eof(tmp_path: pathlib.Path) -> None:
    """A paging overshoot returns an empty slice with lines_returned=0, never a negative count."""
    (tmp_path / "abc.txt").write_text("a\nb\nc\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    out = d.dispatch("read_file", {"path": "abc.txt", "start_line": 10, "limit": 5})
    assert _dumps(out) == (
        '{"content": "", "size": 0, "lines_total": 3, "start_line": 10, "lines_returned": 0}'
    )


@pytest.mark.parametrize("args", [{}, {"start_line": 1}, {"start_line": 1, "limit": None}])
def test_wire_read_file_folder(tmp_path: pathlib.Path, args: dict[str, Any]) -> None:
    """A whole listing is its entries alone, with none of a range's counts."""
    sub = tmp_path / "d"
    sub.mkdir()
    (sub / "a.txt").write_text("", encoding="utf-8")
    (sub / "b.txt").write_text("", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    out = d.dispatch("read_file", {"path": "d", **args})
    assert _dumps(out) == '{"entries": ["a.txt", "b.txt"]}'


@pytest.mark.parametrize(
    ("args", "entries", "counts"),
    [
        pytest.param(
            {"limit": 2},
            '["a.txt", "b/"]',
            '"lines_total": 3, "start_line": 1, "lines_returned": 2',
            id="limit alone",
        ),
        pytest.param(
            {"start_line": 2},
            '["b/", "c.txt"]',
            '"lines_total": 3, "start_line": 2, "lines_returned": 2',
            id="start_line alone",
        ),
        pytest.param(
            {"start_line": 2, "limit": 1},
            '["b/"]',
            '"lines_total": 3, "start_line": 2, "lines_returned": 1',
            id="both",
        ),
        pytest.param(
            {"start_line": 9, "limit": 5},
            "[]",
            '"lines_total": 3, "start_line": 9, "lines_returned": 0',
            id="past the end",
        ),
    ],
)
def test_wire_read_file_folder_range(
    tmp_path: pathlib.Path, args: dict[str, int], entries: str, counts: str
) -> None:
    """A range counts entries as a file's range counts lines; `hidden` stays the folder's count."""
    sub = tmp_path / "d"
    (sub / "b").mkdir(parents=True)
    for name in ("a.txt", "c.txt", "key"):
        (sub / name).write_text("", encoding="utf-8")
    cfg = config_model.Config.model_validate({"sandbox": {"hide_paths": [str(sub / "key")]}})
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch("read_file", {"path": "d", **args})
    assert _dumps(out) == f'{{"entries": {entries}, {counts}, "hidden": 1}}'


# --- filesystem-write family (applied + preview) -----------------------------


def test_wire_apply_edit_applied(tmp_path: pathlib.Path) -> None:
    """The model still gets the path and list, even when the summary omits the path."""
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    out = d.dispatch(
        "apply_edit",
        {"path": "new.txt", "edits": [{"kind": "create", "new_string": "x\n"}]},
    )
    assert _dumps(out) == '{"applied": ["create"], "path": "new.txt"}'
    changed = d.dispatch(
        "apply_edit",
        {
            "path": "new.txt",
            "edits": [
                {"old_string": "x", "new_string": "y"},
                {"old_string": "y", "new_string": "z"},
            ],
        },
    )
    assert _dumps(changed) == '{"applied": ["replace", "replace"], "path": "new.txt"}'
    assert out.summary() == "create applied"
    assert changed.summary() == "2 edits: replace, replace"


def test_wire_apply_edit_preview_carries_would_apply(tmp_path: pathlib.Path) -> None:
    (tmp_path / "f.py").write_text("x = 1\n", encoding="utf-8")
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    out = d.dispatch(
        "apply_edit",
        {
            "path": "f.py",
            "preview": True,
            "edits": [{"kind": "replace", "old_string": "x = 1", "new_string": "x = 99"}],
        },
    )
    w = _wire(out)
    # Preview shape: fixed key order, and would_apply present ONLY for apply_edit.
    assert list(w) == [
        "preview",
        "path",
        "diff",
        "hunks",
        "bytes_before",
        "bytes_after",
        "truncated",
        "would_apply",
    ]
    assert w["preview"] is True
    assert w["would_apply"] == ["replace"]
    assert w["hunks"] == 1


def test_wire_apply_patch_preview_omits_would_apply(tmp_path: pathlib.Path) -> None:
    (tmp_path / "f.py").write_text("x = 1\n", encoding="utf-8")
    patch = "--- a/f.py\n+++ b/f.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    out = d.dispatch("apply_patch", {"path": "f.py", "patch": patch, "preview": True})
    w = _wire(out)
    assert list(w) == [
        "preview",
        "path",
        "diff",
        "hunks",
        "bytes_before",
        "bytes_after",
        "truncated",
    ]


# --- run-control family ------------------------------------------------------


def test_wire_finish_session(tmp_path: pathlib.Path) -> None:
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    out = d.dispatch("finish_session", {"summary": "done", "result": {"k": 1}})
    assert _dumps(out) == '{"acknowledged": true, "summary": "done", "result": {"k": 1}}'


def test_wire_finish_session_null_result(tmp_path: pathlib.Path) -> None:
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    out = d.dispatch("finish_session", {"summary": "done"})
    assert _dumps(out) == '{"acknowledged": true, "summary": "done", "result": null}'


def test_wire_finish_planning(tmp_path: pathlib.Path) -> None:
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path), mode="plan")
    out = d.dispatch("finish_planning", {"summary": "s", "plan_markdown": "# Plan\n"})
    assert _dumps(out) == '{"acknowledged": true, "summary": "s", "plan_bytes": 7}'


def test_wire_ask_user(tmp_path: pathlib.Path) -> None:
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=_config(tmp_path),
        prompts=operator_prompts.OperatorPrompts(
            questioner=lambda request: operator_prompts.QuestionAnswer(
                tuple("ans" for _ in request.questions), "stdin"
            )
        ),
    )
    out = d.dispatch("ask_user", {"questions": [{"question": "q?", "options": ["a", "b"]}]})
    assert _dumps(out) == '{"id": "question-1", "status": "answered", "answers": ["ans"]}'


# --- DAG family (dynamic ULID ids -> pin order + shape) ----------------------


def test_wire_add_task_order(tmp_path: pathlib.Path) -> None:
    cur = curator.GraphCurator(layout.SessionLayout(state_dir=tmp_path / ".agent6", session_id="r"))
    root = cur.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None, draft=models.TaskNodeDraft(title="root", created_by="planner")
        )
    )
    d = dispatch.ToolDispatcher(
        root=tmp_path, config=_config(tmp_path), curator=cur, run_root_node_id=root.id
    )
    w = _wire(d.dispatch("add_task", {"title": "sub"}))
    assert list(w) == ["id", "parent_id", "title", "status"]
    assert w["id"].isdigit() and w["id"] != root.id  # the run's next number, not the root's
    assert (w["parent_id"], w["title"], w["status"]) == (root.id, "sub", "pending")


# --- execution family (jail-backed; mock run_in_jail) ------------------------


def _cmd_result(**kw: Any):
    from agent6 import kinds

    base = dict(argv=("x",), returncode=0, stdout="", stderr="", duration_s=0.5, exec_failed=False)
    base.update(kw)
    return kinds.CommandResult(**base)


@pytest.mark.parametrize(
    "text",
    [
        "\x1b[32m.\x1b[0m",
        "\x1b]0;title\x07.",
        "\x1b]8;;https://example.org\x1b\\.\x1b]8;;\x1b\\",
        "\x1bPpayload\x1b\\.",
        "\x1b_apc\x1b\\\x1b^pm\x1b\\\x1bXsos\x1b\\.",
        ".\x1b]0;unfinished",
    ],
)
def test_exec_result_drops_terminal_escapes(text: str) -> None:
    """Terminal escape sequences in either captured stream do not reach the model."""
    result = result_format.exec_result(_cmd_result(stdout=text, stderr=text)).to_wire()
    assert result["stdout"] == result["stderr"] == "."


def test_exec_result_preserves_non_escape_characters() -> None:
    """Scrubbing command output preserves CRLF, progress frames and non-escape characters."""
    text = "first\rsecond\r\n\tthird\n\x07\x08"
    result = result_format.exec_result(_cmd_result(stdout=text, stderr=text)).to_wire()
    assert result["stdout"] == result["stderr"] == text


def test_command_escape_bytes_do_not_consume_the_wire_cap() -> None:
    """The harness's cap sees command text without the escape bytes."""
    text = "\x1b[32m.\x1b[0m" * 1000
    payload = _dumps(result_format.exec_result(_cmd_result(stdout=text)))
    cap = dataclasses.replace(result_fit.TOOL_RESULT_CAP, limit=2000)
    capped, _ = result_fit.cap_tool_result(payload, tool_name="run_command", cap=cap)
    assert json.loads(capped)["stdout"] == "." * 1000


def test_a_coloured_failure_has_the_plain_failure_signature() -> None:
    """Colour changes do not make the same verify failure read as a different failure."""
    plain = result_format.exec_result(_cmd_result(returncode=1, stderr="AssertionError: want 3"))
    coloured = result_format.exec_result(
        _cmd_result(returncode=1, stderr="\x1b[31mAssertionError:\x1b[0m want 3")
    )
    assert nudges.verify_failure_signature(coloured.stdout, coloured.stderr) == (
        nudges.verify_failure_signature(plain.stdout, plain.stderr)
    )


@pytest.mark.parametrize("name", ["run_command", "run_verify_command", "run_metric_command"])
def test_command_results_and_log_tails_are_scrubbed(
    tmp_path: pathlib.Path, name: str, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """Every execution handler gives the model and the journal escape-free output."""
    from agent6.sessions import event_log

    toml = _VALID_TOML
    config_path = tmp_path / "agent6.toml"
    config_path.write_text(toml, encoding="utf-8")
    logs = tmp_path / "logs.jsonl"
    d = build_dispatcher(
        root=tmp_path,
        config=config_model.load_config(config_path),
        events=event_log.EventSink(logs),
    )
    d.metric = directive.parse_metric_spec("maximize 'score: ([0-9.]+)' -- true")
    with mock.patch.object(
        jail_session.JailSession,
        "run",
        return_value=_cmd_result(stdout="\x1b[32mscore: 42\x1b[0m", stderr="\x1b[31merr\x1b[0m"),
    ):
        out = d.dispatch(name, {"argv": ["true"]} if name == "run_command" else {}).to_wire()
    assert out["stdout"] == "score: 42" and out["stderr"] == "err"
    if name == "run_metric_command":
        assert out["score"] == 42.0
    events = [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()]
    tail = next(event for event in events if "stdout_tail" in event)
    assert tail["stdout_tail"] == "score: 42" and tail["stderr_tail"] == "err"


def test_metric_pattern_reads_raw_output_before_the_scrub_and_clip(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """An operator's regex can still match escape bytes in an early score line."""
    toml = _VALID_TOML
    config_path = tmp_path / "agent6.toml"
    config_path.write_text(toml, encoding="utf-8")
    d = build_dispatcher(root=tmp_path, config=config_model.load_config(config_path))
    d.metric = directive.parse_metric_spec("maximize '\\x1b\\[31mSCORE: ([0-9.]+)' -- true")
    with mock.patch.object(
        jail_session.JailSession,
        "run",
        return_value=_cmd_result(stdout="\x1b[31mSCORE: 42\x1b[0m\n" + "y" * 25_000),
    ):
        out = d.dispatch("run_metric_command", {}).to_wire()
    assert out["score"] == 42.0
    assert out["stdout"] == "SCORE: 42\n" + "y" * 25_000


def test_wire_read_background_command(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """A look that finds a command ended reported the time until that look as its duration."""
    data = b"\x1b[32mout\x1b[0m\n"
    handoff = kinds.BackgroundHandoff(
        argv=("sleep", "60"),
        handle="42",
        stdout="\x1b[32mout\x1b[0m\n" + "x" * 25_000,
        stderr="\x1b[31merr\x1b[0m\n",
        duration_s=900.0,
    )
    session = mock.Mock(spec=jail_session.JailSession)
    session.close.return_value = ""  # a clean close emits no degradation
    session.run.return_value = handoff

    def read_capture(handle: str, *, offset: int, limit: int) -> jail_session.BackgroundRead:
        chunk = data[offset : offset + limit]
        return jail_session.BackgroundRead(
            data=chunk, next_offset=offset + len(chunk), size=len(data)
        )

    session.read_background.side_effect = read_capture
    session.status_background.return_value = jail_session.BackgroundStatus(
        running=True, returncode=None, error=""
    )
    session.stop_background.return_value = jail_session.Stopped(
        returncode=-9, survivors=frozenset()
    )
    d = build_dispatcher(root=tmp_path, config=_config(tmp_path), session_dir=tmp_path / "run")
    with (
        mock.patch.object(
            d,
            "_command_access",
            dataclasses.replace(d._jail_access("run_command"), session=session),
        ),
        mock.patch.object(background, "time") as clock,
    ):
        try:
            clock.monotonic.return_value = 1000.0
            out = d.dispatch("run_command", {"argv": ["sleep", "60"]}).to_wire()
            assert out["returncode"] is None and out["still_running"] is True
            assert out["stdout"] == "out\n" + "x" * 25_000 and out["stderr"] == "err\n"
            args = {"id": out["background_id"], "wait_s": 0}
            clock.monotonic.return_value = 1002.0
            live = d.dispatch("read_background", args)
            assert _dumps(live) == (
                '{"background_id": "bg1", "command": "sleep 60", "state": "running",'
                ' "returncode": null, "duration_s": 902.0, "still_running": true, "output": "out"}'
            )
            assert live.summary() == "[bg1] running: sleep 60"
            session.status_background.return_value = jail_session.BackgroundStatus(
                running=False, returncode=7, error=""
            )
            clock.monotonic.return_value = 1005.0
            ended = d.dispatch("read_background", args)
            assert _dumps(ended) == (
                '{"background_id": "bg1", "command": "sleep 60", "state": "exited",'
                ' "returncode": 7, "duration_s": null, "still_running": false, "output": "out"}'
            )
            clock.monotonic.return_value = 2000.0
            assert d.dispatch("read_background", args).to_wire() == ended.to_wire()
            assert d.dispatch("read_background", {}).to_wire() == {
                "shells": ["[bg1] exited (exit 7): sleep 60"]
            }
            # A wait that sees the command run and then end knows its run time.
            running = jail_session.BackgroundStatus(running=True, returncode=None, error="")
            session.status_background.side_effect = itertools.chain(
                [running] * 2, itertools.repeat(session.status_background.return_value)
            )
            second = d.dispatch("run_command", {"argv": ["sleep", "60"]}).to_wire()
            clock.monotonic.return_value = 2004.0
            watched = d.dispatch("read_background", {"id": second["background_id"], "wait_s": 5})
            assert (watched.to_wire()["state"], watched.to_wire()["duration_s"]) == (
                "exited",
                904.0,
            )
            clock.monotonic.return_value = 3000.0
            assert (
                d.dispatch("read_background", args | {"id": "bg2"}).to_wire() == watched.to_wire()
            )
        finally:
            d.close()


def test_wire_run_verify(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    d = build_dispatcher(root=tmp_path, config=_config(tmp_path))
    with mock.patch.object(jail_session.JailSession, "run", return_value=_cmd_result(stdout="ok")):
        out = d.dispatch("run_verify_command", {})
    # The gate names itself: the worker never chose this command, so without
    # it a real failure and a stale gate look identical from the result.
    wire = _wire(out)
    record = wire.pop("verification")
    assert record["verify_id"] and record["outcome"] == "passed"
    assert record["tree_before"] is None and record["tree_after"] is None
    assert _dumps(wire) == (
        '{"returncode": 0, "stdout": "ok", "stderr": "", "duration_s": 0.5,'
        ' "exec_failed": false, "stdout_truncated": false, "stderr_truncated": false,'
        ' "command": "true"}'
    )


def test_wire_run_verify_timeout_names_the_cap(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """A verify killed at verify_timeout_s reaches the model as timed_out with the cap.

    A bare returncode 124 with empty output was indistinguishable from a failing suite, and
    SWE-bench runs re-called the 240s gate back to back.
    """
    toml = _VALID_TOML.replace(
        'verify.command = ["true"]', 'verify.command = ["true"]\nverify.timeout_s = 240'
    )
    p = tmp_path / "agent6.toml"
    p.write_text(toml, encoding="utf-8")
    d = build_dispatcher(root=tmp_path, config=config_model.load_config(p))
    with mock.patch.object(
        jail_session.JailSession,
        "run",
        return_value=_cmd_result(returncode=124, duration_s=240.1, timed_out=True),
    ):
        out = d.dispatch("run_verify_command", {})
    wire = _wire(out)
    record = wire.pop("verification")
    assert record["verify_id"] and record["outcome"] == "timed_out"
    assert record["timeout_s"] == 240.0
    assert _dumps(wire) == (
        '{"returncode": 124, "stdout": "", "stderr": "", "duration_s": 240.1,'
        ' "exec_failed": false, "stdout_truncated": false, "stderr_truncated": false,'
        ' "command": "true", "timed_out": true, "timeout_s": 240.0}'
    )


def test_exit_124_has_no_timeout_label(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """A command's own exit 124 stays a failure in evidence, wire data and summaries."""
    d = build_dispatcher(root=tmp_path, config=_config(tmp_path))
    with mock.patch.object(
        jail_session.JailSession, "run", return_value=_cmd_result(returncode=124)
    ):
        out = d.run_verify()
    assert out.verification is not None and out.verification.outcome == "failed"
    for result in (out, results.MetricResult.from_exec(out, None)):
        assert "timed_out" not in result.to_wire()
        assert "timed out" not in result.summary()


def test_wire_run_command(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    d = build_dispatcher(root=tmp_path, config=_config(tmp_path))
    with mock.patch.object(
        jail_session.JailSession,
        "run",
        return_value=_cmd_result(returncode=3, stdout="o", stderr="e"),
    ):
        out = d.dispatch("run_command", {"argv": ["echo", "hi"]})
    assert _dumps(out) == (
        '{"returncode": 3, "stdout": "o", "stderr": "e", "duration_s": 0.5, "exec_failed": false,'
        ' "stdout_truncated": false, "stderr_truncated": false}'
    )


@pytest.mark.parametrize("returncode", [-15, None])
def test_wire_exec_result_stopped_by_operator(returncode: int | None) -> None:
    """An operator stop stays on the wire even when the command's exit code is unknown."""
    from agent6.tools import results

    result = results.ExecResult(
        returncode=returncode,
        stdout="starting\n",
        stderr="warning\n",
        duration_s=8.0,
        exec_failed=False,
        stopped_by_operator=True,
    )
    code = "null" if returncode is None else "-15"
    assert _dumps(result) == (
        f'{{"returncode": {code}, "stdout": "starting\\n", "stderr": "warning\\n",'
        ' "duration_s": 8.0, "exec_failed": false, "stopped_by_operator": true}'
    )


def test_wire_exec_result_moved_by_operator() -> None:
    """A hand-back did not say whether the operator or the check-in ended the wait."""
    handed_back = results.ExecResult(
        returncode=None,
        stdout="starting\n",
        stderr="",
        duration_s=8.0,
        exec_failed=False,
        background_id="bg1",
    )
    moved = dataclasses.replace(handed_back, moved_by_operator=True)
    head = (
        '{"returncode": null, "stdout": "starting\\n", "stderr": "", "duration_s": 8.0,'
        ' "exec_failed": false, "still_running": true, "background_id": "bg1"'
    )
    assert _dumps(handed_back) == head + "}"
    assert _dumps(moved) == head + ', "moved_by_operator": true}'
    # Only a command that still runs was moved: a stop leaves no handle.
    for no_handle in (
        dataclasses.replace(moved, returncode=0, background_id=""),
        dataclasses.replace(moved, stopped_by_operator=True),
    ):
        assert "moved_by_operator" not in no_handle.to_wire()
    # The wire dict alone carries the field: the summary and the journal row do not.
    assert moved.summary() == handed_back.summary() == "still running as bg1 after 8.0s"
    assert "moved_by_operator" not in result_format.command_outcome("run_command", moved)


def test_dispatch_keeps_streams_whole_for_the_fit(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """The dispatcher does not clip a command before the harness saves it."""
    d = build_dispatcher(root=tmp_path, config=_config(tmp_path))
    big = "x" * 25_000
    with mock.patch.object(jail_session.JailSession, "run", return_value=_cmd_result(stdout=big)):
        out = d.dispatch("run_command", {"argv": ["echo", "hi"]})
    stdout = _wire(out)["stdout"]
    assert stdout == big
    d.metric = directive.parse_metric_spec("minimize 'CYCLES: (\\d+)' -- /usr/bin/true")
    with mock.patch.object(
        jail_session.JailSession, "run", return_value=_cmd_result(stdout="CYCLES: 42")
    ):
        out = d.dispatch("run_metric_command", {})
    assert _dumps(out) == (
        '{"returncode": 0, "stdout": "CYCLES: 42", "stderr": "", "duration_s": 0.5,'
        ' "exec_failed": false, "score": 42.0,'
        ' "stdout_truncated": false, "stderr_truncated": false}'
    )


def test_metric_score_survives_the_display_clip(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """The metric score comes from the command's unclipped output.

    Parsed from the display-clipped stdout, a real score before the tail window was lost, or a
    permissive pattern matched the clip marker's own dropped-byte count.
    """
    toml = _VALID_TOML
    p = tmp_path / "agent6.toml"
    p.write_text(toml, encoding="utf-8")
    d = build_dispatcher(root=tmp_path, config=config_model.load_config(p))
    d.metric = directive.parse_metric_spec("minimize '(\\d+)' -- /usr/bin/true")
    stdout = "CYCLES: 42\n" + "y" * 25_000
    with mock.patch.object(
        jail_session.JailSession, "run", return_value=_cmd_result(stdout=stdout)
    ):
        out = d.dispatch("run_metric_command", {})
    assert _wire(out)["score"] == 42.0


# --- error shape (loop wraps a raised ToolError) -----------------------------


def test_wire_tool_error_shape(tmp_path: pathlib.Path) -> None:
    """The model-facing error bytes are driven through the loop's error path, not a rebuilt dict.

    Rebuilding it here pinned the test's own literal and left the producer unpinned.
    """
    from agent6.harness import loop_state

    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    with pytest.raises(tool_errors.ToolError) as exc:
        d.dispatch("no_such_tool", {})

    wf = mock.MagicMock()
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    content = tool_effects.note_tool_error(wf, state, "no_such_tool", {}, exc.value)
    assert content == '{"error": "Unknown tool: no_such_tool"}'


def test_the_tool_error_log_line_names_the_tool_once(tool_context: dispatch.ToolContext) -> None:
    """A tool raises the bare message; the logger prefixes the tool's name."""
    from agent6.harness import loop_state
    from agent6.tools import skill_tools

    with pytest.raises(tool_errors.ToolError) as exc:
        skill_tools.use_skill(tool_context, {"name": "x"})
    assert str(exc.value).startswith("unknown or disabled skill 'x'")
    wf = mock.MagicMock()
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    tool_effects.note_tool_error(wf, state, "use_skill", {}, exc.value)
    wf.log.assert_called_with(f"  tool_error: use_skill: {exc.value}")


def test_image_result_keeps_bytes_out_of_json_and_repr() -> None:
    """The model reads one sentence; the metadata and the bytes stay out of its JSON."""
    image = kinds.MediaAttachment(b"private pixels", "image/png", "page.png")
    result = results.ReadMediaResult(image)
    assert result.attachments == (image,)
    assert image.byte_size == 14
    assert image.sha256 == hashlib.sha256(b"private pixels").hexdigest()
    assert "private pixels" not in repr(image)
    assert result.to_wire() == {"content": "image: page.png, 1 KiB; the image is attached below"}
    assert image.metadata() == {
        "source_label": "page.png",
        "media_type": "image/png",
        "byte_size": 14,
        "sha256": image.sha256,
        "payload_omitted": True,
    }
    assert "private pixels" not in json.dumps(result.to_wire())
    assert results.RawResult({"content": "text"}).attachments == ()


@pytest.mark.parametrize("media_type", ["text/plain", "image/svg+xml", "image/PNG", ""])
def test_image_attachment_rejects_other_media_types(media_type: str) -> None:
    """The attachment accepts only the four supported image media types."""
    with pytest.raises(ValueError, match="media type"):
        kinds.MediaAttachment(b"pixels", media_type, "page.png")


def test_pdf_uses_the_shared_attachment_shape() -> None:
    """PDF is one more media type with the same metadata-only result contract."""
    document = kinds.MediaAttachment(b"%PDF-1.7\nprivate", "application/pdf", "page.pdf")
    result = results.ReadMediaResult(document)
    assert result.attachments == (document,)
    assert result.summary() == "document: page.pdf, 1 KiB"
    assert result.to_wire() == {
        "content": "document: page.pdf, 1 KiB; the document is attached below"
    }
    assert document.metadata()["media_type"] == "application/pdf"
    assert "private" not in json.dumps(result.to_wire())


def test_media_limits_count_original_bytes_and_separate_documents() -> None:
    """Image totals and document totals share one budget without spending each other's quota."""
    from agent6 import media

    budget = media.AttachmentBudget()
    image = kinds.MediaAttachment(b"x" * (2 * 1024 * 1024), "image/png", "p")
    document = kinds.MediaAttachment(b"x" * (10 * 1024 * 1024), "application/pdf", "d")
    assert budget.refusal(image) == ""
    assert budget.refusal(image) == ""
    assert "4 MiB" in budget.refusal(image)
    assert budget.refusal(document) == ""
    assert "one document" in budget.refusal(document)
    assert "2 MiB" in media.AttachmentBudget().refusal(
        dataclasses.replace(image, data=image.data + b"x")
    )
    assert "10 MiB" in media.AttachmentBudget().refusal(
        dataclasses.replace(document, data=document.data + b"x")
    )
    budget = media.AttachmentBudget()
    for _ in range(4):
        assert budget.refusal(dataclasses.replace(image, data=b"x")) == ""
    assert "four images" in budget.refusal(dataclasses.replace(image, data=b"x"))


_MIB = 1024 * 1024
_SHRINK = "Crop or convert the image."
_EXTRACT = "Extract the document text."


@pytest.mark.parametrize("append_only", [False, True])
@pytest.mark.parametrize(
    ("media_type", "held", "size", "limit", "advice", "append_only_advice"),
    [
        ("image/png", (), 2 * _MIB + 1, "2 MiB per image", _SHRINK, _SHRINK),
        (
            "image/png",
            (1, 1, 1, 1),
            1,
            "four images per turn and request",
            "To see this image, call `read_file` on it in a later turn.",
            "A later turn cannot deliver this image while the request holds four images.",
        ),
        (
            "image/png",
            (2 * _MIB, _MIB),
            2 * _MIB,
            "4 MiB of images per turn and request",
            _SHRINK,
            _SHRINK,
        ),
        ("application/pdf", (), 10 * _MIB + 1, "10 MiB per document", _EXTRACT, _EXTRACT),
        (
            "application/pdf",
            (1,),
            1,
            "one document per turn and request",
            "To see this document, call `read_file` on it in a later turn.",
            _EXTRACT,
        ),
    ],
    ids=["image size", "image count", "image total", "document size", "document count"],
)
def test_each_media_refusal_resolves_its_own_limit(
    append_only: bool,
    media_type: str,
    held: tuple[int, ...],
    size: int,
    limit: str,
    advice: str,
    append_only_advice: str,
) -> None:
    """A count limit was followed by the advice to crop or convert, which changes no count."""
    from agent6 import media

    budget = media.AttachmentBudget(append_only=append_only)
    for held_size in held:
        kept = kinds.MediaAttachment(b"x" * held_size, media_type, "first")
        assert budget.refusal(kept) == ""
    refused = kinds.MediaAttachment(b"x" * size, media_type, "last")
    assert budget.refusal(refused) == (
        f"Cannot deliver {refused.modality} 'last': the limit is {limit}."
        f" {append_only_advice if append_only else advice}"
    )
