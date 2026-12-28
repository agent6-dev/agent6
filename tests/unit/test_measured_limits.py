# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The automatic compaction limits, sized by the provider's token count of the last request.

Each run is built from a config, as the app builds one. Its worker reports a prompt count: the
characters agent6 counts in the request, over the characters per token that the test sets.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
from typing import Any

import pytest

from agent6 import kinds
from agent6.app import execution_harness
from agent6.config import model as config_model
from agent6.config import provider_config
from agent6.harness import (
    driver_parts,
    loop,
    loop_advice,
    loop_conversation,
    loop_drive,
    loop_prepare,
    loop_state,
    operator_bridge,
    run_chain,
)
from agent6.harness.compaction import driver, window
from agent6.models import registry
from agent6.providers import anthropic_parse, provider_types
from agent6.sessions import event_log, ipc_requests, journal_types
from agent6.tools import results
from agent6.viewmodel import events, log_line
from tests import price_env
from tests.unit import test_anthropic_compaction as captured
from tests.unit import test_compaction_writers as writers
from tests.unit import test_endpoint_strategy as exchanges
from tests.unit import test_harness

# The table's windows; a request keeps 16,384 tokens of them free.
_WINDOWS = [("claude/claude-opus-5-6", 1_000_000), ("claude/claude-sonnet-4-5", 200_000)]
_RESERVE = 16_384


class _Dispatcher(test_harness._StubDispatcher):
    execution_id = "execution"

    def dispatch(
        self, name: str, raw_input: dict[str, Any], *, origin: object = None
    ) -> results.ToolResult:
        return results.RawResult({"ok": True})


class _Worker:
    """Call one tool per turn, and count each prompt at a number of characters per token.

    Attributes:
        ratio: The characters per token; None for an endpoint that reports no count.
        joined: The last prompt of a reply that joins two requests; 0 for a reply to one.
        refused: The numbers of the requests that it refuses for their length.
        requests: The messages of each worker request.
        measured: The characters, tokens and model call id of each worker request.
        summaries: How many worker requests came before each endpoint summary.
    """

    def __init__(self, conversation: loop_conversation.Conversation, ratio: float | None) -> None:
        self.conversation = conversation
        self.ratio = ratio
        self.joined = 0
        self.refused: tuple[int, ...] = ()
        self.requests: list[list[dict[str, Any]]] = []
        self.measured: list[window.MeasuredRatio] = []
        self.summaries: list[int] = []

    def call(self, **kw: Any) -> provider_types.ProviderResponse:
        if isinstance(kw.get("compaction"), provider_types.Summarize):
            self.summaries.append(len(self.requests))
            return anthropic_parse.parse_response(captured.SAMPLES["compact"]["response"])
        if isinstance(kw["messages"][-1]["content"], str):
            return writers.response("short handoff")  # the instruction to write a summary
        self.requests.append(kw["messages"])
        chars = self._chars(**kw)
        tokens = round(chars / self.ratio) if self.ratio is not None else 0
        call_id = kw["context"].call_context.model_call_id
        self.measured.append(window.MeasuredRatio(chars, tokens, call_id))
        n = len(self.requests)
        if n in self.refused:
            raise provider_types.RequestTooLongError("Prompt is too long")
        reply = test_harness._tool_resp("grep", {"n": n}, tool_id=f"n{n}")
        return dataclasses.replace(reply, input_tokens=tokens, last_prompt_tokens=self.joined)

    def _chars(self, **kw: Any) -> int:
        """Count the request as agent6 does, less the results that its clearing edit names."""
        whole = window.request_prefix_chars(kw["system"], kw["tools"]) + window.context_chars(
            self.conversation
        )
        if (edit := kw.get("compaction")) is None:
            return whole
        sizes = _result_sizes(self.conversation.to_wire())
        return whole - sum(sizes[: len(sizes) - edit.keep])


def _result_sizes(messages: list[dict[str, Any]]) -> list[int]:
    return [
        len(block["content"])
        for message in messages
        for block in message["content"]
        if block["type"] == "tool_result"
    ]


def _config(model: str, **compaction: object) -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "providers": {
                "anthropic": {"backend": "anthropic"},
                "chatgpt": {"backend": "chatgpt"},
                "claude": {"backend": "claude_code"},
                "gateway": {"backend": "openai", "base_url": "https://gateway.example/v1"},
                "openai": {"backend": "openai"},
            },
            "models": {"default": {"model": model}},
            "compaction": compaction,
        }
    )


def _parts(
    wf: loop.Harness, cfg: config_model.Config, worker: Any, tmp_path: pathlib.Path
) -> driver_parts.DriverParts:
    """Build the parts of a run's harness from a config, by the app's own function."""
    return execution_harness.build_driver_parts(
        wf,
        cfg=cfg,
        role=kinds.session_kind(wf.mode).role,
        provider=worker,
        helper=writers.Writer(writers.response("short handoff")),
        chain=run_chain.RunChain(tmp_path),
        settings=(),
        web_search=False,
        spawner=None,
        log=test_harness._silent,
    )


def _harness(
    tmp_path: pathlib.Path, cfg: config_model.Config, worker: Any, **kw: Any
) -> loop.Harness:
    dispatcher: Any = _Dispatcher()
    kw.setdefault("logger", test_harness._silent)
    kw.setdefault("max_turns", 2)
    return loop.Harness(
        build_parts=functools.partial(_parts, cfg=cfg, worker=worker, tmp_path=tmp_path),
        dispatcher=dispatcher,
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
        **kw,
    )


def _drive(
    wf: loop.Harness, conv: loop_conversation.Conversation
) -> tuple[str, list[dict[str, Any]]]:
    """Drive a run to its end; return its reason and its compaction rows."""
    ended = loop_drive.drive_loop(
        wf,
        system="s",
        conversation=conv,
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="task",
    )
    assert wf.events is not None
    rows = [json.loads(line) for line in wf.events.path.read_text().splitlines()]
    return ended.reason, [row for row in rows if row["type"].startswith("compact.")]


def _talk(*sizes: int) -> loop_conversation.Conversation:
    """Return a history of the model's texts of these sizes, each with a message after it."""
    conv = loop_conversation.Conversation()
    conv.notice("task", origin="operator")
    for n, size in enumerate(sizes):
        conv.assistant([{"type": "text", "text": f"TEXT{n} ".ljust(size, "x")}])
        conv.notice("next", origin="operator")
    return conv


@pytest.mark.parametrize("review", [False, True])
@pytest.mark.parametrize(("model", "tokens"), _WINDOWS)
def test_a_summary_starts_at_the_measured_size_of_the_window(
    tmp_path: pathlib.Path, model: str, tokens: int, review: bool
) -> None:
    """At 4 characters per token the limit was over the whole window of a Claude model."""
    # Above the limit for 2.5 characters per token, below the one for 4.
    conv = _talk(int((tokens - _RESERVE) * 3.2))
    worker = _Worker(conv, 2.5)
    session: dict[str, Any] = {}
    if review:
        session = {"mode": "reviewer", "contract": kinds.ConversationContract("s", "task", 3)}
    ended, rows = _drive(_harness(tmp_path, _config(model), worker, **session), conv)
    assert ended == "max_turns"
    assert [row["type"] for row in rows] == ["compact.summarize.call", "compact.summarize.done"]
    assert rows[-1]["reason"] == "size"
    # The first request has no count before it, so it is sent whole.
    assert ["TEXT0" in str(request) for request in worker.requests] == [True, False]


@pytest.mark.parametrize(("model", "tokens"), _WINDOWS)
def test_tool_results_are_dropped_at_the_measured_share_of_the_window(
    tmp_path: pathlib.Path, model: str, tokens: int
) -> None:
    """They were dropped at 67% of an Opus window and not at 45%."""
    # 1.4 characters per token of the window: the limit is 1.125 at 2.5, and 1.8 at 4.
    size = tokens // 20
    conv = exchanges._reads(28, name="grep", size=size)
    worker = _Worker(conv, 2.5)
    _, rows = _drive(_harness(tmp_path, _config(model), worker), conv)
    assert [row["type"] for row in rows] == ["compact.dropped"]
    whole, kept = (sum(_result_sizes(request)) for request in worker.requests)
    assert whole == 28 * size
    # The drop aims at half the limit.
    assert kept <= int(tokens * 2.5 * 0.45) // 2 < kept + size


def test_an_endpoint_summary_follows_the_count_of_the_reply_before_it(
    tmp_path: pathlib.Path,
) -> None:
    """The endpoint counts no result that it clears, so the characters leave them out too."""
    # Tool results of 2.0 and a text of 0.8 characters per token of the window. The first
    # request clears more than half of the results.
    conv = exchanges._reads(40, name="grep", size=50_000)
    conv.assistant([{"type": "text", "text": "x" * 800_000}])
    conv.notice("next", origin="operator")
    worker = _Worker(conv, 2.5)
    wf = _harness(tmp_path, _config("anthropic/claude-opus-5-6"), worker, max_turns=1)
    _, rows = _drive(wf, conv)
    assert [row["type"] for row in rows] == [
        "compact.dropped",
        "compact.summarize.call",
        "compact.summarize.done",
    ]
    assert rows[0]["count"] == 22 and rows[-1]["reason"] == "size"
    assert len(worker.requests) == 1 and worker.summaries == [1]


def test_a_small_window_keeps_half_of_its_measured_limit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A window of 32,768 tokens holds 40,960 characters below its reserve at 2.5 per token."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg = _config("gateway/m")
    price_env.write(
        {"m": [1, 2]}, name="gateway", entry=cfg.providers["gateway"], windows={"m": 32_768}
    )
    conv = _talk(*[6_200] * 6)
    worker = _Worker(conv, 2.5)
    _, rows = _drive(_harness(tmp_path, cfg, worker), conv)
    assert [row["type"] for row in rows] == ["compact.summarize.call", "compact.summarize.done"]
    first, second = map(str, worker.requests)
    assert all(f"TEXT{n} " in first for n in range(6))
    # Three texts fit in 20,480 characters, and none more; the 32,768 of 4 per token hold five.
    assert [f"TEXT{n} " in second for n in range(6)] == [False] * 3 + [True] * 3


@pytest.mark.parametrize(
    ("model", "written", "ratio", "limits"),
    [
        ("claude/claude-opus-5-6", {}, None, (1_800_000, 3_934_464, 80_000)),
        ("claude/claude-opus-5-6", {}, 2.66, (1_197_000, 2_616_418, 80_000)),
        ("claude/claude-sonnet-4-5", {}, None, (360_000, 734_464, 80_000)),
        ("claude/claude-sonnet-4-5", {}, 2.66, (239_400, 488_418, 80_000)),
        # The ratio measured on a GPT model moves its limits by less than 2%.
        ("chatgpt/gpt-x", {}, None, (489_600, 1_022_464, 80_000)),
        ("chatgpt/gpt-x", {}, 4.06, (496_944, 1_037_800, 80_000)),
        ("gateway/small", {}, None, (58_982, 65_536, 32_768)),
        ("gateway/small", {}, 2.5, (36_864, 40_960, 20_480)),
        ("gateway/small", {}, 8, (117_964, 131_072, 65_536)),
        # An endpoint that writes the summary replays no turns, so the cap on them stays.
        ("anthropic/claude-opus-5-6", {}, 2.5, (36_864, 40_960, 80_000)),
        # No window, and the window of the public price list.
        ("gateway/unknown", {}, 2.5, (256_000, 768_000, 80_000)),
        ("openai/gpt-x", {}, 2.5, (256_000, 768_000, 80_000)),
        ("gateway/unknown", {"keep_recent_chars": 500_000}, 2.5, (256_000, 768_000, 384_000)),
        (
            "claude/claude-opus-5-6",
            {"drop_at_chars": 50_000, "summarize_at_chars": 100_000},
            2.5,
            (50_000, 100_000, 80_000),
        ),
    ],
)
def test_the_limits_in_force(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    written: dict[str, object],
    ratio: float | None,
    limits: tuple[int, int, int],
) -> None:
    """Only a limit that the window sizes follows the ratio."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg = _config(model, **written)
    for name, windows in {
        "anthropic": {"claude-opus-5-6": 32_768},
        "chatgpt": {"gpt-x": 272_000},
        "gateway": {"small": 32_768},
    }.items():
        price_env.write({}, name=name, entry=cfg.providers[name], windows=windows)
    price_env.write_list(
        {"openai/gpt-x": [8, 40]},
        url=provider_config.DEFAULT_PRICE_LIST,
        windows={"openai/gpt-x": 1_050_000},
    )
    conv = _talk(100)
    state = loop_state.LoopState("task", 0)
    if ratio is not None:
        measured = window.MeasuredRatio(round(100_000 * ratio), 100_000, "call")
        state.last_prompt = window.MeasuredPrompt(100_000, conv.messages, measured)
    wf = _harness(tmp_path, cfg, _Worker(conv, ratio))
    settings = loop_prepare.compaction_context(wf, conv, state, []).settings
    in_force = (settings.drop_at_chars, settings.summarize_at_chars, settings.keep_recent_chars)
    assert in_force == limits


def test_a_provider_without_a_count_leaves_the_limits_at_four_characters_per_token(
    tmp_path: pathlib.Path,
) -> None:
    conv = _talk(int((200_000 - _RESERVE) * 3.2))
    worker = _Worker(conv, None)
    _, rows = _drive(_harness(tmp_path, _config("claude/claude-sonnet-4-5"), worker), conv)
    assert rows == [] and all("TEXT0" in str(request) for request in worker.requests)


def test_a_picked_model_starts_at_four_characters_per_token(tmp_path: pathlib.Path) -> None:
    """The ratio was the old model's. The first reply of the new one brings its own."""
    conv = _talk(int((200_000 - _RESERVE) * 3.2))
    worker = _Worker(conv, 2.5)
    picks = [None, ipc_requests.DriverPick("claude/claude-haiku-4-5", "", ()), None]

    def change(wf: loop.Harness, pick: ipc_requests.DriverPick) -> driver_parts.DriverParts:
        return _parts(wf, _config(pick.model), worker, tmp_path)

    bridge = operator_bridge.OperatorBridge(
        take_pick=lambda: picks.pop(0), change_driver=change, record_driver=lambda _wf: None
    )
    cfg = _config("claude/claude-sonnet-4-5")
    _drive(_harness(tmp_path, cfg, worker, bridge=bridge, max_turns=3), conv)
    # Without the pick the second request is the short one.
    assert ["TEXT0" in str(request) for request in worker.requests] == [True, True, False]


def _turn(
    wf: loop.Harness, conv: loop_conversation.Conversation, state: loop_state.LoopState
) -> window.MeasuredPrompt:
    """Send one request, put its reply and the result in the history, and return its count."""
    ctx = loop_advice.turn_context(wf, state, turn=1, execution_start=1)
    got = loop_drive.turn_provider_call(wf, conv, [], state, turn=1, ctx=ctx)
    assert isinstance(got, provider_types.ProviderResponse)
    use = conv.assistant(got.raw["content"]).tool_uses[0]
    conv.results([loop_conversation.ToolResultItem(use.id, "ok", use)])
    assert state.last_prompt is not None
    return state.last_prompt


def test_a_reply_that_joins_two_requests_keeps_the_ratio_before_it(tmp_path: pathlib.Path) -> None:
    """Its count holds the reply to the first request, which the history does not hold."""
    conv = _talk(50_000)
    worker = _Worker(conv, 2.5)
    wf = _harness(tmp_path, _config("claude/claude-opus-5-6"), worker)
    state = loop_state.LoopState("task", 0, system="s")
    assert _turn(wf, conv, state).ratio == worker.measured[0]
    worker.joined = 90_000
    joined = _turn(wf, conv, state)
    assert (joined.tokens, joined.ratio) == (90_000, worker.measured[0])
    # The ratio before counts no longer once the history it was measured on is gone.
    conv.restart("handoff")
    joined = _turn(wf, conv, state)
    assert (joined.tokens, joined.ratio) == (90_000, None)


@pytest.mark.parametrize("change", ["none", "clear", "drop", "summary"])
def test_a_ratio_holds_while_the_history_it_was_measured_on_stands(
    tmp_path: pathlib.Path, change: str
) -> None:
    conv = exchanges._reads(4, name="grep", size=2_000)
    cfg = _config("claude/claude-opus-5-6", keep_recent_turns=0)
    wf = _harness(tmp_path, cfg, _Worker(conv, 2.5))
    state = loop_state.LoopState("task", 0, system="s")
    _turn(wf, conv, state)
    context = loop_prepare.compaction_context(wf, conv, state, [])
    assert context.settings.summarize_at_chars == pytest.approx(2_459_040, rel=1e-3)
    compactor = driver.Tiered()
    if change == "clear":
        assert compactor.clear_context(context, strict=False, starting_task="", request=None)
    elif change == "drop":
        compactor.drop(context, cold=True)
    elif change == "summary":
        assert compactor.too_long(context)
    after = loop_prepare.compaction_context(wf, conv, state, []).settings.summarize_at_chars
    assert after == (context.settings.summarize_at_chars if change == "none" else 3_934_464)


def _numbers(sizing: dict[str, Any], *names: str) -> tuple[Any, ...]:
    return tuple(sizing[name] for name in names)


_LIMITS = ("limits_source", "drop_at_chars", "summarize_at_chars", "keep_recent_chars")
_RATIO = ("chars_per_token", "ratio_call_id", "ratio_chars", "ratio_tokens")
_CONSTANT = (4, "", 0, 0)


def _measured(ratio: window.MeasuredRatio) -> tuple[Any, ...]:
    return ratio.chars / ratio.tokens, ratio.model_call_id, ratio.chars, ratio.tokens


def test_a_size_summary_records_the_numbers_it_was_decided_on(tmp_path: pathlib.Path) -> None:
    """No row told why a summary started, or why none did."""
    conv = _talk(int((1_000_000 - _RESERVE) * 3.2))
    worker = _Worker(conv, 2.5)
    _, rows = _drive(_harness(tmp_path, _config("claude/claude-opus-5-6"), worker), conv)
    call, _ = rows
    sizing, first = call["sizing"], worker.measured[0]
    limits = registry.compaction_thresholds(
        1_000_000,
        drop_override=None,
        summarize_override=None,
        chars_per_token=first.chars / first.tokens,
    )
    assert call["reason"] == "size"
    assert "limits" not in sizing
    assert _numbers(sizing, *_LIMITS) == ("window", *limits, 80_000)
    assert _numbers(sizing, *_RATIO) == _measured(first)
    assert _numbers(sizing, "window_tokens", "window_source") == (1_000_000, "bundled")
    assert sizing["prompt_tokens"] == first.tokens
    # The reply and its result came after the measured request.
    assert first.chars < sizing["request_chars"] < first.chars + 1_000
    assert sizing["request_chars"] > sizing["summarize_at_chars"]


def test_a_drop_records_the_tool_results_it_was_decided_on(tmp_path: pathlib.Path) -> None:
    """One pass can replace a repeated result and drop others: both rows have its numbers."""
    conv = exchanges._reads(27, name="grep", size=10_000)
    again = conv.assistant(
        [{"type": "tool_use", "id": "again", "name": "grep", "input": {"n": 0}}]
    ).tool_uses[0]
    conv.results([loop_conversation.ToolResultItem(again.id, "r" * 10_000, again)])
    worker = _Worker(conv, 2.5)
    _, rows = _drive(_harness(tmp_path, _config("claude/claude-sonnet-4-5"), worker), conv)
    assert [row["type"] for row in rows] == ["compact.deduped", "compact.dropped"]
    sizing = rows[0]["sizing"]
    assert rows[1]["sizing"] == sizing
    newest = _result_sizes(worker.requests[1])[-1]
    assert sizing["tool_result_chars"] == 28 * 10_000 + newest > sizing["drop_at_chars"]
    assert _numbers(sizing, *_RATIO) == _measured(worker.measured[0])
    assert _numbers(sizing, "window_tokens", "limits_source") == (200_000, "window")


def test_a_clearing_step_records_the_results_not_yet_cleared(tmp_path: pathlib.Path) -> None:
    """The first request has no count before it. The next step leaves out what is cleared."""
    conv = exchanges._reads(40, name="grep", size=50_000)
    worker = _Worker(conv, 2.5)
    wf = _harness(tmp_path, _config("anthropic/claude-opus-5-6"), worker)
    state = loop_state.LoopState("task", 0, system="s")
    _turn(wf, conv, state)
    exchanges._with_reads(conv, 6, name="grep", size=50_000)
    _turn(wf, conv, state)
    assert wf.events is not None
    written = [json.loads(line) for line in wf.events.path.read_text().splitlines()]
    one, two = (row for row in written if row["type"] == "compact.dropped")
    assert one["count"] == 22 and one["sizing"]["tool_result_chars"] == 40 * 50_000
    assert _numbers(one["sizing"], *_RATIO, "prompt_tokens") == (*_CONSTANT, None)
    assert _numbers(one["sizing"], *_LIMITS) == ("window", 1_800_000, 3_934_464, 80_000)
    kept = (40 - 22 + 6) * 50_000 + len("ok")
    assert two["sizing"]["tool_result_chars"] == kept > two["sizing"]["drop_at_chars"]
    assert _numbers(two["sizing"], *_RATIO) == _measured(worker.measured[0])
    assert two["sizing"]["prompt_tokens"] == worker.measured[0].tokens


def test_a_length_refusal_records_the_numbers_of_the_refused_request(
    tmp_path: pathlib.Path,
) -> None:
    """A second refusal has the numbers of the short history, which nothing has measured."""
    conv = _talk(100_000, 100_000)
    worker = _Worker(conv, 2.5)
    worker.refused = (2, 3)
    _, rows = _drive(_harness(tmp_path, _config("claude/claude-opus-5-6"), worker), conv)
    one, call, _, two = rows
    assert [row["type"] for row in (one, call, two)] == [
        "compact.too_long",
        "compact.summarize.call",
        "compact.too_long",
    ]
    assert one["sizing"]["limits_source"] == two["sizing"]["limits_source"] == "window"
    assert one["sizing"]["request_chars"] == worker.measured[1].chars
    assert _numbers(one["sizing"], *_RATIO) == _measured(worker.measured[0])
    assert one["sizing"]["prompt_tokens"] == worker.measured[0].tokens
    # The summary replaces the history that was refused.
    assert call["reason"] == "too_long" and call["sizing"] == one["sizing"]
    assert two["sizing"]["request_chars"] == worker.measured[2].chars < 150_000
    assert _numbers(two["sizing"], *_RATIO, "prompt_tokens") == (*_CONSTANT, None)


def test_configured_limits_are_recorded_as_written(tmp_path: pathlib.Path) -> None:
    """No ratio sized them, but the count of the last prompt still stands beside them."""
    conv = _talk(150_000)
    worker = _Worker(conv, 2.5)
    cfg = _config("claude/claude-opus-5-6", drop_at_chars=100_000, summarize_at_chars=200_000)
    wf = _harness(tmp_path, cfg, worker)
    state = loop_state.LoopState("task", 0, system="s")
    _turn(wf, conv, state)
    conv.notice("x" * 60_000, origin="operator")
    context = loop_prepare.compaction_context(wf, conv, state, [])
    assert context.sizing().model_dump() == {
        "request_chars": 1 + window.context_chars(conv),
        "tool_result_chars": len("ok"),
        "prompt_tokens": worker.measured[0].tokens,
        "window_tokens": 1_000_000,
        "window_source": "bundled",
        "chars_per_token": 4,
        "ratio_call_id": "",
        "ratio_chars": 0,
        "ratio_tokens": 0,
        "limits_source": "configured",
        "drop_at_chars": 100_000,
        "summarize_at_chars": 200_000,
        "keep_recent_chars": 80_000,
    }


def test_an_unknown_window_is_recorded_as_none(tmp_path: pathlib.Path) -> None:
    conv = _talk(100)
    wf = _harness(tmp_path, _config("gateway/unknown"), _Worker(conv, 2.5))
    state = loop_state.LoopState("task", 0)
    sizing = loop_prepare.compaction_context(wf, conv, state, []).sizing().model_dump()
    assert _numbers(sizing, "window_tokens", "window_source") == (None, "")
    assert _numbers(sizing, *_LIMITS) == ("default", 256_000, 768_000, 80_000)


@pytest.mark.parametrize(
    "row",
    [
        {"type": "compact.dropped", "count": 2, "calls": ["grep 'a'"]},
        {"type": "compact.deduped", "count": 1, "calls": ["grep 'a'"]},
        {"type": "compact.summarize.call", "writer": "helper", "messages": 9},
        {"type": "compact.too_long", "error": "Prompt is too long", "compacted": False},
    ],
    ids=lambda row: row["type"],
)
def test_the_numbers_change_no_line_and_no_record_that_a_reader_shows(
    tmp_path: pathlib.Path, row: dict[str, Any]
) -> None:
    """A row of an older journal has no numbers, and both rows read the same."""
    conv = _talk(100)
    wf = _harness(tmp_path, _config("claude/claude-opus-5-6"), _Worker(conv, 2.5))
    context = loop_prepare.compaction_context(wf, conv, loop_state.LoopState("task", 0), [])
    numbered = {**row, "sizing": context.sizing().model_dump()}
    if row["type"] == "compact.summarize.call":
        numbered["reason"] = "size"  # new on this row too
    record = journal_types.EVENT_TYPES[row["type"]]
    for written in (row, numbered):
        record.model_validate({k: v for k, v in written.items() if k != "type"})
    assert log_line.format_log_line(numbered) == log_line.format_log_line(row)
    old, new = (events.parse_event(written) for written in (row, numbered))
    assert type(old) is type(new)
    if not isinstance(new, events.RawEvent):
        assert old == new
