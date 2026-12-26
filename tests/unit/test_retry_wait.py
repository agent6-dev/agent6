# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The journal, the shared view and the retry item say when a provider is called again."""

from __future__ import annotations

import json
import pathlib
import time
import types
from typing import Any

import httpx2
import pytest

from agent6.app import role_providers
from agent6.app.session import setup
from agent6.harness import operator_bridge, provider_call
from agent6.providers import transport
from agent6.sessions import event_log, ipc
from agent6.tools import dispatch
from agent6.viewmodel import events, format, transcript
from agent6.viewmodel.session import records
from agent6.viewmodel.session import state as session_state
from agent6.viewmodel.session import view as session_view
from tests.unit import test_harness, test_provider_settings

_REFUSED = httpx2.ConnectError("[Errno 111] Connection refused")


def _journal(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *replies: httpx2.Response | httpx2.HTTPError,
    stop: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """Run one worker turn against scripted HTTP replies.

    Args:
        root: The run's folder.
        monkeypatch: Scripts the replies, and records each sleep of a wait in place of it.
        replies: What each request gets, in order.
        stop: The operator stops the run once it waits.

    Returns:
        The journal's rows, and the seconds the worker waited.
    """
    cfg = test_provider_settings._config()
    sink = event_log.EventSink(root / "logs.jsonl")
    budget = setup.budget_tracker(cfg)
    provider = role_providers.InstrumentedProvider(
        inner=role_providers.build_role_provider(
            cfg, "worker", transcript_sink=None, budget=budget, events=sink
        ),
        actor="worker",
        model="example",
        provider_name="p",
        events=sink,
        budget=budget,
    )
    slept: list[float] = []
    script = iter(replies)

    def post(_url: str, **_request: object) -> httpx2.Response:
        reply = next(script)
        if isinstance(reply, httpx2.HTTPError):
            raise reply
        return reply

    def asked() -> ipc.StopRequest | None:
        return ipc.StopRequest(execution="execution", now=True) if stop and slept else None

    monkeypatch.setattr(transport, "http_post", post)
    monkeypatch.setattr(
        provider_call,
        "time",
        types.SimpleNamespace(monotonic=time.monotonic, sleep=slept.append),
    )
    test_harness._wf(
        root,
        config=cfg,
        provider=provider,
        dispatcher=dispatch.ToolDispatcher(root=root, config=cfg),
        events=sink,
        call=provider_call.CallSettings(),
        bridge=operator_bridge.OperatorBridge(stop=asked),
        max_turns=1,
    ).run("Check the parser.")
    rows = [json.loads(line) for line in sink.path.read_text(encoding="utf-8").splitlines()]
    return rows, sum(slept)


def _retry(rows: list[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    """Return the one `provider.retry` row and its place in the journal."""
    ((place, row),) = [(i, r) for i, r in enumerate(rows) if r["type"] == "provider.retry"]
    return place, row


def _item(rows: list[dict[str, Any]]) -> str:
    """Return the retry item the conversation shows."""
    items = transcript.fold_transcript(rows)
    (body,) = [i.body for i in items if i.call_id is not None and i.call_id.startswith("retry:")]
    return body


def _call(rows: list[dict[str, Any]]) -> records.ModelCallView:
    call = session_state.fold_session(rows).last_model_call
    assert call is not None
    return call


def test_a_refused_connection_journals_the_wait_it_takes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The screen read `working…` for up to 30 s, and the journal did not hold the delay."""
    rows, waited = _journal(tmp_path, monkeypatch, _REFUSED, test_provider_settings._success())
    place, retry = _retry(rows)
    assert 1 <= waited <= 2  # the first backoff
    assert retry["delay_s"] == pytest.approx(waited)
    assert _item(rows).endswith("Connection refused; next attempt in 2 s")
    # The time it waits until, as `attach --json` says it.
    started = events.event_epoch(retry["ts"])
    assert started is not None
    state = session_state.fold_session(rows[: place + 1])
    call = session_view.session_state_as_dict(state)["last_model_call"]
    assert call["retry_at"] == started + retry["delay_s"]
    # The next attempt journals its request, and no second model.call.
    assert rows[place + 1]["type"] == "provider.request"
    assert _call(rows[: place + 2]).retry_at is None


def test_the_journal_holds_the_wait_a_server_asks_for(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `Retry-After` longer than the backoff is the wait."""
    busy = httpx2.Response(429, headers={"retry-after": "50"}, text="slow down")
    rows, waited = _journal(tmp_path, monkeypatch, busy, test_provider_settings._success())
    _, retry = _retry(rows)
    assert retry["delay_s"] == 50 and waited == pytest.approx(50)
    assert _item(rows).endswith("slow down; next attempt in 50 s")


def test_a_retry_at_once_waits_for_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output cap's respelling is sent again at once, so its item has no second half."""
    refusal = httpx2.Response(400, text="Use max_completion_tokens instead of max_tokens")
    rows, waited = _journal(tmp_path, monkeypatch, refusal, test_provider_settings._success())
    place, retry = _retry(rows)
    assert retry["delay_s"] == 0 and waited == 0
    assert _item(rows).endswith("retrying with max_completion_tokens instead of max_tokens")
    assert _call(rows[: place + 1]).retry_at is None


def test_a_stop_during_the_wait_ends_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stopped run waits for no attempt, though its last retry named one."""
    rows, waited = _journal(tmp_path, monkeypatch, _REFUSED, stop=True)
    place, retry = _retry(rows)
    assert waited < retry["delay_s"] and rows[-1]["type"] == "session.stop"
    assert _call(rows[: place + 1]).retry_at is not None
    assert _call(rows[: place + 2]).retry_at is None
    assert _call(rows).retry_at is None


def test_an_older_journal_shows_no_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A journal written before the field reads as it did: no time is guessed."""
    rows, _ = _journal(tmp_path, monkeypatch, _REFUSED, test_provider_settings._success())
    place, retry = _retry(rows)
    del retry["delay_s"]
    assert _item(rows).endswith("Connection refused")
    assert _call(rows[: place + 1]).retry_at is None


@pytest.mark.parametrize(
    "row",
    [
        {"type": "model.call", "actor": "worker", "model": "m"},
        {"type": "model.result", "actor": "worker", "ok": False, "error": "refused"},
        {"type": "provider.request", "actor": "worker"},
        # A `claude` process journals no request: its words or its outcome show that it ran.
        {"type": "model.thinking_delta", "actor": "worker", "text": "Hm"},
        {"type": "model.text_delta", "actor": "worker", "text": "Hi"},
        {"type": "model.attempt", "actor": "worker", "attempt": 2, "ok": True},
        {"type": "session.stop", "reason": "interrupted"},
        {"type": "session.resume"},
    ],
    ids=lambda row: row["type"],
)
def test_the_wait_ends_with_the_next_attempt_the_call_or_the_execution(
    row: dict[str, Any],
) -> None:
    """A time left behind would count down for a call that runs, or for a run that ended."""
    waits: list[dict[str, Any]] = [
        {"type": "session.start", "user_task": "t", "mode": "run"},
        {"type": "model.call", "actor": "worker", "model": "m"},
        {"type": "provider.retry", "attempt": 1, "error": "x", "ts": 1000, "delay_s": 30.0},
        # A child goes on while its parent waits.
        {"type": "parallel.child_activity", "child": "kid", "activity": "started"},
    ]
    assert _call(waits).retry_at == 1030
    call = session_state.fold_session([*waits, row]).last_model_call
    assert call is None or call.retry_at is None


@pytest.mark.parametrize("delay", [None, True, "30", -1, float("nan"), float("inf")])
def test_a_delay_no_writer_wrote_shows_no_wait(delay: object) -> None:
    """A hand-edited row neither breaks the fold nor counts down."""
    row = {"type": "provider.retry", "attempt": 1, "error": "x", "ts": 1000, "delay_s": delay}
    rows: list[dict[str, Any]] = [{"type": "model.call", "actor": "worker", "model": "m"}, row]
    assert _call(rows).retry_at is None
    assert _item(rows) == "provider error, retrying (attempt 1 failed): x"


@pytest.mark.parametrize(
    ("now", "words"),
    [
        (1000.0, "retrying in 30s"),
        (1000.5, "retrying in 30s"),
        (1029.0, "retrying in 1s"),
        (1029.75, "retrying in 1s"),
        (1030.0, ""),
        (1031.0, ""),
    ],
)
def test_the_countdown_rounds_up_and_stops_at_the_attempt(now: float, words: str) -> None:
    """The last second reads 1, and no reading is 0 or less."""
    assert format.retry_countdown(1030.0, now=now) == words
    assert not format.retry_countdown(None, now=now)
