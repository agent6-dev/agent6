# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A compaction's summary is no reply of the model's: no surface shows it, whoever writes it."""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import os
import pathlib
from collections.abc import Callable
from typing import Any

import pytest
from textual import widgets

from agent6 import budget, paths
from agent6.app import btw, role_providers
from agent6.harness.compaction import driver, writers
from agent6.providers import anthropic_parse, provider_types
from agent6.sessions import event_log, journal, process
from agent6.ui.acp import model as acp_model
from agent6.ui.acp import runner, stream, updates
from agent6.ui.acp import server as acp_server
from agent6.ui.acp import session as acp_session
from agent6.ui.cli import console_render, sessions_transcript
from agent6.ui.tui import app as tui_app
from agent6.ui.web import model as web_model
from agent6.viewmodel import transcript
from agent6.viewmodel.session import state
from tests.tui import test_machines, waits
from tests.unit import test_compaction_writers

_WRITERS: tuple[writers.Writer, ...] = ("worker", "helper", "endpoint")
_FIRST, _ANSWER = "I count the lines first.", "It has 120 lines."
_THOUGHT, _SUMMARY = "SUMMARY thought", "SUMMARY of the work so far"


class _Model:
    """Think, then stream a reply, or the summary to a request that holds a conversation."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)

    def call(
        self,
        *,
        messages: list[dict[str, Any]],
        compaction: provider_types.CompactionRequest | None = None,
        text_delta_callback: Callable[[str], None] | None = None,
        thinking_delta_callback: Callable[[str], None] | None = None,
        **_kwargs: Any,
    ) -> provider_types.ProviderResponse:
        if thinking_delta_callback is not None:
            thinking_delta_callback(_THOUGHT if messages else "Hm.")
        if compaction is not None:
            # The endpoint's summary comes whole, in a block of its own.
            block = {"type": "compaction", "content": _SUMMARY, "signature": "s"}
            usage = {"input_tokens": 10, "output_tokens": 5}
            return anthropic_parse.parse_response(
                {"content": [block], "stop_reason": "compaction", "usage": usage}
            )
        text = _SUMMARY if messages else self.replies.pop(0)
        if text_delta_callback is not None:
            for piece in (text[:9], text[9:]):
                text_delta_callback(piece)
        return test_compaction_writers.response(text)


def _journaled(folder: pathlib.Path, writer: writers.Writer) -> list[dict[str, Any]]:
    """Journal a session that replies, compacts, answers and ends, and return its rows.

    The providers and the strategy write the rows, as in a run. An endpoint summarizes after a long
    reply, so its summary also follows the answer.
    """
    sink = event_log.EventSink(folder / "logs.jsonl")
    tracker = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)

    def provider(actor: str, *replies: str, streams: bool) -> role_providers.InstrumentedProvider:
        return role_providers.InstrumentedProvider(
            inner=_Model(*replies),
            actor=actor,
            model="m",
            provider_name="p",
            events=sink,
            budget=tracker,
            stream_text=streams,
        )

    worker = provider("worker", _FIRST, _ANSWER, streams=True)
    helper = provider("helper:summarizer", streams=False)

    def summarize() -> None:
        summarizer = "helper" if writer == "helper" else "worker"
        turn = test_compaction_writers.context(worker, helper, [], summarizer=summarizer)
        strategy = driver.Endpoint() if writer == "endpoint" else driver.Tiered()
        assert strategy.summarize_and_restart(dataclasses.replace(turn, emit=sink.emit))

    sink.emit(journal.SessionStart(user_task="Count.", mode="run", execution_id="e1"))
    worker.call(system="s", messages=[])
    summarize()
    worker.call(system="s", messages=[])
    if writer == "endpoint":
        summarize()
    sink.emit(
        journal.SessionStop(execution_id="e1", reason="answered", last_turn=2, summary=_ANSWER)
    )
    rows = [json.loads(line) for line in sink.path.read_text(encoding="utf-8").splitlines()]
    assert _SUMMARY in [row.get("text") for row in rows], "the journal keeps the summary's call"
    return rows


def _cut_mid_summary(folder: pathlib.Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cut the journal where the first summary has streamed and not returned, its worker alive."""
    call = next(row["model_call_id"] for row in rows if row["type"] == "compact.summarize.call")
    attempts = [
        index
        for index, row in enumerate(rows)
        if row["type"] == "model.attempt" and row["model_call_id"] == call
    ]
    cut = rows[: attempts[0]]
    (folder / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in cut))
    process.write_worker_pid(folder, os.getpid(), "e1")
    return cut


@pytest.fixture(params=_WRITERS)
def writer(request: pytest.FixtureRequest) -> writers.Writer:
    return request.param


def test_the_conversation_holds_the_marker_and_no_summary(
    tmp_path: pathlib.Path, writer: writers.Writer
) -> None:
    """The worker's and the endpoint's summary stood there as a reply, above the only label.

    After an answer, the endpoint's also made the end line repeat the answer.
    """
    items = transcript.fold_transcript(_journaled(tmp_path, writer))
    kept = f"{0 if writer == 'endpoint' else 1} recent messages kept verbatim"
    marker = ("marker", f"context compacted: {len(_SUMMARY)}-char summary, {kept}")
    assert [(item.kind, item.body) for item in items] == [
        ("task", "Count."),
        ("thinking", "Hm."),
        ("text", _FIRST),
        marker,
        ("thinking", "Hm."),
        ("text", _ANSWER),
        *([marker] if writer == "endpoint" else []),
        ("done", _ANSWER),
    ]
    assert items[-1].said


def test_the_terminal_prints_the_marker_and_no_summary(
    tmp_path: pathlib.Path, writer: writers.Writer
) -> None:
    """`run` and `attach` streamed the summary, and the thought before it, as the model's words."""
    out = io.StringIO()
    view = console_render.ConsoleView(out, color=False)
    for row in _journaled(tmp_path, writer):
        view.feed(row)
    said = out.getvalue()
    assert "SUMMARY" not in said
    assert said.index(_FIRST) < said.index("── context compacted: ") < said.index(_ANSWER)
    assert said.count(_ANSWER) == 1


def test_the_live_call_streams_the_replies_and_no_summary(
    tmp_path: pathlib.Path, writer: writers.Writer
) -> None:
    """The web's live block and the dashboard's output pane streamed the summary as it came."""
    rows = _journaled(tmp_path, writer)
    folded, streamed = state.initial_state(), set[str]()
    for row in rows:
        folded = state.apply_event(folded, row)
        if (call := folded.last_model_call) is not None:
            streamed |= {call.streamed_thinking, call.streamed_text}
    assert streamed == {"", "Hm.", _FIRST[:9], _FIRST, _ANSWER[:9], _ANSWER}
    call = state.fold_session(_cut_mid_summary(tmp_path, rows)).last_model_call
    assert call is not None and call.in_flight, "the call itself still shows as at work"
    preview = str(web_model.recent_conversation(tmp_path)["text"])
    assert _FIRST in preview and "SUMMARY" not in preview


def test_the_terminal_ui_shows_a_working_model_and_no_summary(
    tmp_path: pathlib.Path, writer: writers.Writer
) -> None:
    """The conversation's live pane and the dashboard streamed the summary as it came."""
    _cut_mid_summary(tmp_path, _journaled(tmp_path, writer))

    async def scenario() -> None:
        app = tui_app.Agent6TUI(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            live = app._conv.query_one("#conv-live", widgets.Static)
            await waits.wait_for(pilot, lambda: bool(str(live.content)), "the live pane")
            assert "working…" in str(live.content) and "SUMMARY" not in str(live.content)
            app.action_toggle_dashboard()
            body = app._dash.query_one("#stream-body", widgets.Static)
            await waits.wait_for(pilot, lambda: bool(str(body.content)), "the output pane")
            assert "working…" in str(body.content) and "SUMMARY" not in str(body.content)

    asyncio.run(scenario())


def test_the_machine_watch_shows_the_replies_and_no_summary(
    tmp_path: pathlib.Path, writer: writers.Writer
) -> None:
    """An agent state's log pane, which draws its own rows, printed the summary among them."""
    pair = test_machines._Pair(tmp_path)
    pair.enter("0000-work")
    pair.log("0000-work", *_journaled(tmp_path, writer)[1:])

    async def scenario() -> None:
        async with test_machines._watching(pair, (100, 30)) as (screen, rows):
            screen._flush_pending()
            shown = "\n".join(rows())
            assert _FIRST in shown and _ANSWER in shown and "SUMMARY" not in shown

    asyncio.run(scenario())


def test_an_editor_gets_the_marker_and_no_summary(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, writer: writers.Writer
) -> None:
    """An editor got the summary as the agent's message, streamed and replayed alike.

    The line breaks that end the answer belong to the answer's message, not to the summary's call.
    """
    rows = _journaled(tmp_path, writer)
    sent: list[acp_model.Update] = []

    def take(_session: str, update: acp_model.Update) -> None:
        sent.append(update)

    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    monkeypatch.setattr(server, "update", take)
    session = acp_session.Session(acp_id="s", cwd=tmp_path, session_id="run-x")
    logs, announced = tmp_path / "logs.jsonl", runner.Announced(execution_id="1")
    stream.project(server, session, logs, lambda: True, 0, announced)
    streamed = [update for update in sent if isinstance(update, acp_model.MessageChunk)]
    sent.clear()
    updates.replay(rows, session_id="r", cwd=tmp_path, objects_dir=tmp_path, notify=sent.append)
    replayed = [
        update for update in sent if isinstance(update, acp_model.Message | acp_model.MessageChunk)
    ]
    answer = [row["event_id"] for row in rows if row["type"] == "model.call"][2]
    for messages in (streamed, replayed):
        texts = [message.text for message in messages]
        assert "SUMMARY" not in "".join(texts)
        ended = [m.message_id for m in messages if not m.text.strip() or _ANSWER in m.text]
        assert set(ended) <= {answer} and texts.count("\n\n") == 1
    assert "".join(m.text for m in streamed if m.role == "agent") == f"{_FIRST}{_ANSWER}\n\n"
    marks = [m.text for m in replayed if m.text.startswith("[agent6] context compacted: ")]
    assert len(marks) == (2 if writer == "endpoint" else 1)


def test_the_transcript_leaves_the_call_that_summarizes_out(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    writer: writers.Writer,
) -> None:
    """`sessions transcript` held the worker's summary as an assistant turn, with its request.

    A clear right before that call keeps its marker, at the next reply. `--json` keeps the record.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "st"))
    folder = paths.state_dir(tmp_path) / "sessions" / "runs" / "sum"
    (folder / "transcripts").mkdir(parents=True)
    rows = _journaled(folder, writer)
    at = next(i for i, row in enumerate(rows) if row["type"] == "compact.summarize.call")
    rows.insert(at, {"type": "compact.cleared"})
    (folder / "logs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    # What each call sends: the task, then the history and the instruction, then the restart.
    first = [{"role": "user", "content": "Count."}]
    said = [*first, {"role": "assistant", "content": _FIRST}]
    sends = [first, [*said, {"role": "user", "content": "Write the summary now."}]]
    calls = [row for row in rows if row["type"] == "model.result"]
    for seq, row in enumerate(calls, 1):
        messages = sends[seq - 1] if seq <= len(sends) else [{"role": "user", "content": "Go on."}]
        reply = {"choices": [{"message": {"role": "assistant", "content": row["text"]}}]}
        record = {
            "seq": seq,
            "actor": row["actor"],
            "model_call_id": row["model_call_id"],
            "outcome": "completed",
            "request": {"body": {"messages": messages}},
            "response": {"body": reply},
        }
        (folder / "transcripts" / f"{seq}.json").write_text(json.dumps(record))

    def printed(*, as_json: bool = False, seq: str = "") -> tuple[int, str, str]:
        code = sessions_transcript.cmd_transcript(
            "sum", as_json=as_json, no_thinking=False, tools="both", seq=seq
        )
        return code, *capsys.readouterr()

    code, text, _err = printed()
    assert code == 0 and "SUMMARY" not in text and "Write the summary now." not in text
    lines = [line for line in text.splitlines() if line.startswith(("---", "## a", "I", "Go"))]
    assert lines == [
        "## assistant  (seq 1)",
        _FIRST,
        "--- context cleared ---",
        "--- context summarized ---",
        "Go on.",
        "## assistant  (seq 3)",
        _ANSWER,
    ]
    assert "no call 2 in session sum; its calls run from 1 to 3" in printed(seq="2")[2]
    assert len(json.loads(printed(as_json=True)[1])) == len(calls)


def test_a_btw_answers_with_the_reply_and_no_summary(
    tmp_path: pathlib.Path, writer: writers.Writer
) -> None:
    """`/btw` took the last call's text, which was the endpoint's summary after a long answer."""
    _journaled(tmp_path, writer)
    (tmp_path / "manifest.json").write_text(json.dumps({"version": 0, "mode": "ask"}))
    asked = btw.BtwSession(id="quiet-fox-AAAAAA", dir=tmp_path, question="How many lines?")
    assert btw.btw_answer(asked) == _ANSWER


def test_a_failed_summary_call_shows_no_words_and_still_names_the_ends_reason() -> None:
    """The worker's fatal summary error ends the run, so it stays the reason the end line gives."""
    call = {"actor": "worker", "model_call_id": "s"}
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "mode": "run"},
        {"type": "compact.summarize.call", "writer": "worker", "model_call_id": "s"},
        {"type": "model.call", **call},
        {"type": "model.text_delta", "text": "SUMMARY of", **call},
        {"type": "model.result", "ok": False, "error": "key was revoked", **call},
        {"type": "session.stop", "reason": "provider_error", "summary": "provider error at turn 2"},
    ]
    (done,) = transcript.fold_transcript(rows)
    assert (done.kind, done.body) == ("done", "provider error at turn 2: key was revoked")
    assert state.fold_session(rows).end_summary == done.body
