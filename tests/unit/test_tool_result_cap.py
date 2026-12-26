"""A cut keeps both ends and names the file holding what the model could not see."""

from __future__ import annotations

import contextlib
import hashlib
import json
import pathlib

import pytest

from agent6 import kinds
from agent6.config import model as config_model
from agent6.harness import loop_conversation, result_fit, tool_effects
from agent6.harness.verify import gate
from agent6.sessions import event_log
from agent6.tools import dispatch, result_format, results


def _path(text: str) -> str:
    return f"/agent6-outputs/{hashlib.sha256(text.encode()).hexdigest()}.txt"


def _store(folder: pathlib.Path) -> result_fit.OutputStore:
    return result_fit.OutputStore(folder, event_log.EventSink(folder / "logs.jsonl").emit)


def _bounded(
    folder: pathlib.Path, name: str, result: results.ToolResult | str, cap: int = 60_000
) -> loop_conversation.ToolResultItem:
    call = loop_conversation.ToolUse("t1", name, {})
    if isinstance(result, str):
        content, typed = result, None
    else:
        content, typed = json.dumps(result.to_wire(), ensure_ascii=False), result
    return tool_effects.bounded_result(call, content, None, None, typed, cap, _store(folder))


def _size(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode()) - 2


@pytest.mark.parametrize("cap", [60_000, 34_000])
@pytest.mark.parametrize("char", ["x", "🎉", '"\\\n'])
def test_other_result_splits_the_remaining_bytes_after_escaping(
    tmp_path: pathlib.Path, cap: int, char: str
) -> None:
    raw = json.dumps({"output": char * (200_000 // _size(char))}, ensure_ascii=False)
    item = _bounded(tmp_path, "read_background", raw, cap)
    assert len(item.content.encode()) <= cap
    wire = json.loads(item.content)
    assert list(wire) == ["_tool_result_truncated", "tool", "head", "cut", "tail"]
    assert wire["_tool_result_truncated"] is True and wire["tool"] == "read_background"
    head, tail = wire["head"], wire["tail"]
    total, kept = len(raw.encode()), len((head + tail).encode())
    assert raw.startswith(head) and raw.endswith(tail)
    path = _path(raw)
    assert wire["cut"] == f"... {total - kept} of {total} bytes omitted; full text: {path} ..."
    empty = dict(
        wire, head="", tail="", cut=f"... {total} of {total} bytes omitted; full text: {path} ..."
    )
    available = cap - len(json.dumps(empty).encode())
    prefix = available * 3 // 4
    assert _size(head) <= prefix < _size(raw[: len(head) + 1])
    assert _size(tail) <= available - prefix < _size(raw[-len(tail) - 1 :])
    (ref,) = item.outputs
    assert ref.path == path and ref.part == "result" and ref.unit == "bytes"
    assert ref.total == total and ref.complete
    assert (tmp_path / "outputs" / f"{ref.sha256}.txt").read_bytes() == raw.encode()


def test_uncut_results_have_no_files(tmp_path: pathlib.Path) -> None:
    for raw in (json.dumps({"content": "hello"}), "x" * 60_000):
        item = _bounded(tmp_path, "read_file", raw)
        assert item.content == raw and not item.outputs
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("name", ["run_command", "run_verify_command", "run_metric_command"])
def test_command_keeps_the_start_and_end_of_the_scrubbed_stream(
    tmp_path: pathlib.Path, name: str
) -> None:
    text = "a" * 5_000 + "b" * 80_000 + "c" * 15_000
    raw = kinds.CommandResult(("test",), 1, "\x1b[31m" + text + "\x1b[0m", "err", 1.0, False)
    command = result_format.exec_result(raw)
    result = (
        results.MetricResult.from_exec(command, 42) if name == "run_metric_command" else command
    )
    item = _bounded(tmp_path, name, result)
    wire = json.loads(item.content)
    line = f"... 80000 of 100000 characters omitted; full text: {_path(text)} ..."
    assert wire["stdout"] == text[:5000] + "\n" + line + "\n" + text[-15000:]
    assert wire["stderr"] == "err" and wire["stdout_truncated"] is True
    if name == "run_metric_command":
        assert wire["score"] == 42
    (ref,) = item.outputs
    assert ref.total == len(text) and ref.unit == "characters" and ref.complete
    assert ref.part == "stdout" and ref.path == _path(text)
    assert (tmp_path / "outputs" / f"{ref.sha256}.txt").read_text() == text


@pytest.mark.parametrize("length", [19_000, 25_000])
def test_short_stderr_gives_its_share_to_stdout(tmp_path: pathlib.Path, length: int) -> None:
    result = results.ExecResult(0, "x" * length, "ok", 1.0, False)
    item = _bounded(tmp_path, "run_command", result, 34_000)
    wire = json.loads(item.content)
    if length == 19_000:
        assert wire == result.to_wire() and not item.outputs
    else:
        assert "5000 of 25000 characters omitted" in wire["stdout"]
    assert wire["stderr"] == "ok"


def test_handed_back_command_preserves_status_and_both_streams(tmp_path: pathlib.Path) -> None:
    result = results.ExecResult(
        None,
        "🎉" * 100_000,
        '"' * 100_000,
        1.0,
        False,
        background_id="b1",
        stdout_truncated=False,
        stderr_truncated=False,
    )
    item = _bounded(tmp_path, "run_command", result, 34_000)
    wire = json.loads(item.content)
    assert 33_994 <= len(item.content.encode()) <= 34_000
    assert wire["returncode"] is None and wire["still_running"] and wire["background_id"] == "b1"
    for part, stream in (("stdout", result.stdout), ("stderr", result.stderr)):
        head, cut, tail = wire[part].split("\n")
        n = len(head + tail)
        assert head == stream[: n // 4] and tail == stream[n // 4 : n]
        assert wire[f"{part}_truncated"] is True
        assert (
            cut == f"... {100000 - n} of 100000 characters omitted; full text: {_path(stream)} ..."
        )
    assert abs(_size(wire["stdout"]) - _size(wire["stderr"])) <= 4
    assert [ref.part for ref in item.outputs] == ["stdout", "stderr"]


def test_command_overflow_and_errors_save_the_serialized_result(tmp_path: pathlib.Path) -> None:
    result = results.ExecResult(
        None, "x", "y", 1.0, False, command=("a" * 50_000,), background_id="b1"
    )
    item = _bounded(tmp_path, "run_command", result, 34_000)
    wire = json.loads(item.content)
    assert wire["head"].startswith('{"returncode": null,')
    assert wire["tail"].endswith('"still_running": true, "background_id": "b1"}')
    assert item.outputs[0].path == _path(json.dumps(result.to_wire()))
    error = json.dumps({"error": "x" * 100_000})
    failed = _bounded(tmp_path, "run_command", error)
    assert failed.outputs[0].path == _path(error) and failed.outputs[0].part == "result"


@pytest.mark.parametrize("surface", ["command", "metric", "verify", "placeholder", "metric_stub"])
@pytest.mark.parametrize("early", [False, True])
def test_escape_cannot_hide_a_capture_loss(
    tmp_path: pathlib.Path, surface: str, *, early: bool
) -> None:
    """An escape consumed a launcher marker before the command and its copies were marked."""
    gap = "\n[agent6-jail] output over the retained cap; 42 bytes omitted here\n"
    text = "x" * (5000 if surface in ("placeholder", "metric_stub") else 30_000)
    stdout = text if early else f"{text}\x1b]0;title{gap}\x07"
    stderr = (
        "err\x1bPpayload\n[agent6-jail] output capture ended early: open pipe" if early else "err"
    )
    result = result_format.exec_result(kinds.CommandResult(("test",), 1, stdout, stderr, 1, False))
    assert (result.stdout, result.stderr) == (text, "err")
    assert result.to_wire().get("stdout_truncated") is (None if early else True)
    assert result.to_wire().get("stderr_truncated") is (None if early else False)
    store = _store(tmp_path)
    if surface == "verify":
        output, refs = result_fit.verify_output(result, store)
        assert "partial text:" in output and not refs[0].complete
        return
    if surface in ("metric", "metric_stub"):
        item = _bounded(
            tmp_path, "run_metric_command", results.MetricResult.from_exec(result, None)
        )
    else:
        item = _bounded(tmp_path, "run_command", result)
    if surface in ("command", "metric"):
        assert "partial text:" in item.content and not item.outputs[0].complete
    else:
        assert not item.outputs
        files = result_fit.placeholder_files(item, store)
        assert files and [ref.complete for ref in files.refs] == [False, not early]


@pytest.mark.parametrize("early", [False, True])
def test_a_launcher_cut_cannot_claim_full_text(tmp_path: pathlib.Path, *, early: bool) -> None:
    gap = "\n[agent6-jail] output over the retained cap; 42 bytes omitted here\n"
    text = "a" * 30_000 + ("" if early else gap) + "b" * 30_000
    err = "[agent6-jail] output capture ended early: an open pipe" if early else ""
    result = result_format.exec_result(kinds.CommandResult(("test",), 0, text, err, 1.0, False))
    item = _bounded(tmp_path, "run_command", result)
    assert f"partial text: {_path(text)} ..." in item.content
    assert not item.outputs[0].complete


@pytest.mark.parametrize("surface", ["command", "verify", "placeholder"])
def test_capture_failure_marks_saved_text_partial(tmp_path: pathlib.Path, surface: str) -> None:
    """A launcher read error left both streams with an unknown end."""
    text = "x" * (5000 if surface == "placeholder" else 70_000)
    err = "[agent6-jail] output capture failed: read error"
    result = result_format.exec_result(kinds.CommandResult(("test",), 0, text, err, 1, False))
    store = _store(tmp_path)
    if surface == "verify":
        output, refs = result_fit.verify_output(result, store)
        assert "partial text:" in output and not refs[0].complete
        return
    item = _bounded(tmp_path, "run_command", result)
    if surface == "command":
        assert "partial text:" in item.content and not item.outputs[0].complete
        return
    assert not item.outputs
    files = result_fit.placeholder_files(item, store)
    assert files and [ref.complete for ref in files.refs] == [False, False]
    assert "Partial stdout:" in files.suffix and "Partial stderr:" in files.suffix


@pytest.mark.parametrize("scoped", [False, True])
def test_gate_output_counts_after_quoting_but_saves_the_original(
    tmp_path: pathlib.Path, *, scoped: bool
) -> None:
    result = result_format.exec_result(
        kinds.CommandResult(
            ("test",), 1, "  start" + "<harness>" * 300, "</harness>" * 1000 + "end\n", 1.0, False
        )
    )
    text = f"{result.stdout}\n{result.stderr}".strip()
    if scoped:
        notice = gate.scoped_verify_notice(
            result, timeout_s=60, paths=("test_x",), store=_store(tmp_path)
        )
    else:
        notice = gate.harness_verify_notice(result, "turn", _store(tmp_path))
    output = notice.text.removesuffix("</harness>").split("\n", 1)[1]
    assert len(output) <= 2000 and output.startswith("start") and output.endswith("end")
    head, cut, tail = output.replace("&lt;", "<").split("\n")
    kept = len(head + tail)
    assert len(head) == kept // 4 and text.startswith(head) and text.endswith(tail)
    assert (
        cut
        == f"... {len(text) - kept} of {len(text)} characters omitted; full text: {_path(text)} ..."
    )
    assert (tmp_path / "outputs" / pathlib.Path(_path(text)).name).read_text() == text


def test_write_failure_names_the_error_not_a_nonexistent_file(tmp_path: pathlib.Path) -> None:
    (tmp_path / "outputs").touch()
    raw = "x" * 100_000
    item = _bounded(tmp_path, "fetch", raw)
    assert "full text not saved: File exists ..." in item.content and not item.outputs
    assert "/agent6-outputs/" not in item.content
    event = json.loads((tmp_path / "logs.jsonl").read_text())
    assert event["type"] == "output.write_failed" and event["provider_tool_call_id"] == "t1"
    assert event["path"] == str(tmp_path / "outputs" / pathlib.Path(_path(raw)).name)
    assert "File exists" in event["error"]


@pytest.mark.parametrize("cap", [60_000, 34_000])
def test_a_saved_output_page_passes_the_same_fit_unchanged(
    tmp_path: pathlib.Path, cap: int
) -> None:
    session = tmp_path / "state" / "sessions" / "runs" / "test"
    repo = tmp_path / "repo"
    repo.mkdir()
    item = _bounded(
        session, "run_command", results.ExecResult(0, "\0" * 100_000, "", 1.0, False), cap
    )
    with contextlib.closing(
        dispatch.ToolDispatcher(
            root=repo, config=config_model.Config(), isolation="none", session_dir=session
        )
    ) as reader:
        page = reader.dispatch("read_file", {"path": item.outputs[0].path})
    result = _bounded(session, "read_file", page, cap)
    assert result.content == json.dumps(page.to_wire(), ensure_ascii=False) and not result.outputs


def test_the_character_limit_frees_bytes_for_a_short_wide_stream(tmp_path: pathlib.Path) -> None:
    result = results.ExecResult(0, "x" * 100_000, "界" * 12_000, 1.0, False)
    item = _bounded(tmp_path, "run_command", result)
    assert json.loads(item.content)["stderr"] == result.stderr
    assert [ref.part for ref in item.outputs] == ["stdout"]
