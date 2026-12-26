# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the transcript -> conversation renderer (both provider wire shapes)."""

from __future__ import annotations

import json
import os
import pathlib
import re
from typing import Any

import pytest

from agent6 import paths
from agent6.harness.compaction import elision as compaction_elision
from agent6.sessions import process
from agent6.ui.cli import entry
from agent6.viewmodel import transcript_render

_OPENAI = [
    {
        "seq": 1,
        "request": {
            "body": {
                "messages": [
                    {"role": "system", "content": "SYSTEM PROMPT"},
                    {"role": "user", "content": "do X"},
                ]
            }
        },
        "response": {
            "body": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "working on it",
                            "reasoning_content": "let me think",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path":"a.py"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        },
    },
    {
        "seq": 2,
        "request": {
            "body": {
                "messages": [
                    {"role": "system", "content": "SYSTEM PROMPT"},
                    {"role": "user", "content": "do X"},
                    {
                        "role": "assistant",
                        "content": "working on it",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                            }
                        ],
                    },
                    {"role": "tool", "content": "FULL FILE CONTENTS", "tool_call_id": "c1"},
                ]
            }
        },
        "response": {
            "body": {"choices": [{"message": {"role": "assistant", "content": "all done"}}]}
        },
    },
]

_ANTHROPIC = [
    {
        "seq": 1,
        "request": {
            "body": {
                "system": "SYSTEM PROMPT",
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "do X"}]},
                ],
            }
        },
        "response": {
            "body": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "let me think"},
                    {"type": "text", "text": "working on it"},
                    {
                        "type": "tool_use",
                        "id": "u1",
                        "name": "read_file",
                        "input": {"path": "a.py"},
                    },
                ],
            }
        },
    },
    {
        "seq": 2,
        "request": {
            "body": {
                "system": "SYSTEM PROMPT",
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "do X"}]},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "u1",
                                "name": "read_file",
                                "input": {"path": "a.py"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "u1",
                                "content": "FULL FILE CONTENTS",
                            }
                        ],
                    },
                ],
            }
        },
        "response": {
            "body": {"role": "assistant", "content": [{"type": "text", "text": "all done"}]}
        },
    },
]


_RESPONSES = [
    {
        "seq": 1,
        "request": {
            "body": {
                "instructions": "SYSTEM PROMPT",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "do X"}],
                    }
                ],
            }
        },
        "response": {
            "body": {
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "encrypted_content": "OPAQUE",
                        "summary": [{"type": "summary_text", "text": "let me think"}],
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "working on it"}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "c1",
                        "name": "read_file",
                        "arguments": '{"path":"a.py"}',
                    },
                ],
                "status": "end_message",
            }
        },
    },
    {
        "seq": 2,
        "request": {
            "body": {
                "instructions": "SYSTEM PROMPT",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "do X"}],
                    },
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "encrypted_content": "OPAQUE",
                        "summary": [{"type": "summary_text", "text": "let me think"}],
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "working on it"}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "c1",
                        "name": "read_file",
                        "arguments": '{"path":"a.py"}',
                    },
                    {"type": "function_call_output", "call_id": "c1", "output": "file body"},
                ],
            }
        },
        "response": {
            "body": {
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                ],
                "status": "end_message",
            }
        },
    },
]


def test_fold_and_render_the_responses_shape() -> None:
    """A ChatGPT (Responses) transcript folds into messages without printing the echo twice.

    `instructions` is the system message; one model response's reasoning, message and calls make
    one assistant message; a call output is labelled with its call's name.
    """
    messages = transcript_render.fold_conversation(_RESPONSES)
    assert [(t.role, t.seq) for t in messages] == [
        ("system", 1),
        ("user", 1),
        ("assistant", 1),
        ("tool", 1),
        ("assistant", 2),
    ]
    assert messages[0].text == "SYSTEM PROMPT" and messages[1].text == "do X"
    first = messages[2]
    assert first.thinking == "let me think" and first.text == "working on it"
    assert first.tool_calls == [("read_file", '{"path": "a.py"}')]
    assert messages[3].text == "file body" and messages[3].tool_name == "read_file"
    assert messages[4].text == "done"
    md = transcript_render.render_markdown(messages, session_id="s")
    assert "<thinking>\nlet me think\n</thinking>" in md
    assert md.count("working on it") == 1 and "-> read_file" in md


def test_raw_only_reasoning_shows_and_its_replay_folds_once() -> None:
    """Raw-only reasoning was missing, and its replay without the raw text repeated a call."""
    user = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "do X"}]}
    reasoning = {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "raw idea"}]}
    call = {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{}"}
    result = {"type": "function_call_output", "call_id": "c1", "output": "file body"}
    done = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "ok"}],
    }
    transcripts = [
        {
            "seq": 1,
            "request": {"body": {"instructions": "S", "input": [user]}},
            "response": {"body": {"output": [reasoning, call]}},
        },
        {
            "seq": 2,
            "request": {
                "body": {
                    "instructions": "S",
                    "input": [user, {"type": "reasoning", "summary": list[Any]()}, call, result],
                }
            },
            "response": {"body": {"output": [done]}},
        },
    ]
    messages = transcript_render.fold_conversation(transcripts)
    assert [m.role for m in messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert messages[2].thinking == "raw idea"
    assert transcript_render.render_markdown(messages, session_id="s").count("-> read_file") == 1


@pytest.mark.parametrize("transcripts", [_OPENAI, _ANTHROPIC], ids=["openai", "anthropic"])
def test_fold_and_render_both_shapes(transcripts: list[dict[str, Any]]) -> None:
    messages = transcript_render.fold_conversation(transcripts)
    roles = [t.role for t in messages]
    # system, user, assistant(seq1 w/ tool_call), tool result, assistant(seq2)
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    a1 = messages[2]
    assert a1.text == "working on it" and a1.thinking == "let me think"
    assert a1.tool_calls and a1.tool_calls[0][0] == "read_file"
    assert "a.py" in a1.tool_calls[0][1]
    tool = messages[3]
    assert tool.tool_name == "read_file"  # resolved from the call id
    assert tool.text == "FULL FILE CONTENTS"  # full result, not a summary
    assert messages[4].text == "all done"

    md = transcript_render.render_markdown(messages, session_id="r1", show_thinking=True)
    assert "SYSTEM PROMPT" in md and "do X" in md and "all done" in md
    assert "-> read_file(" in md and "FULL FILE CONTENTS" in md
    assert "let me think" in md  # thinking shown


def test_a_null_function_reads_like_a_missing_function_without_hiding_later_calls() -> None:
    calls = [
        {"id": "a", "function": None},
        {"id": "b"},
        {"id": "c", "function": {"name": "read_file", "arguments": "{}"}},
    ]
    body = {"choices": [{"message": {"tool_calls": calls}}]}
    (message,) = transcript_render.fold_conversation([{"seq": 1, "response": {"body": body}}])
    assert message.tool_calls == [("", ""), ("", ""), ("read_file", "{}")]


def test_an_anthropic_notice_does_not_hide_its_tool_result() -> None:
    """The loop can append a notice after results in one canonical user message.

    Rendering that mixed message must keep both the tool output and the later
    notice; treating it as prose discarded the tool I/O promised by the verb.
    """
    transcripts = json.loads(json.dumps(_ANTHROPIC))
    transcripts[1]["request"]["body"]["messages"][2]["content"].append(
        {"type": "text", "text": "review found one concern"}
    )

    messages = transcript_render.fold_conversation(transcripts)

    assert [(message.role, message.text) for message in messages[3:]] == [
        ("tool", "FULL FILE CONTENTS"),
        ("user", "review found one concern"),
        ("assistant", "all done"),
    ]
    rendered = transcript_render.render_markdown(messages, session_id="r1")
    assert "FULL FILE CONTENTS" in rendered
    assert "review found one concern" in rendered


def test_render_flags_hide_thinking_and_tools() -> None:
    messages = transcript_render.fold_conversation(_OPENAI)
    md = transcript_render.render_markdown(
        messages, session_id="r1", show_thinking=False, tools="none"
    )
    assert "let me think" not in md
    assert "-> read_file" not in md and "FULL FILE CONTENTS" not in md
    # calls-only keeps the call line but drops the result
    md2 = transcript_render.render_markdown(messages, session_id="r1", tools="calls")
    assert "-> read_file(" in md2 and "FULL FILE CONTENTS" not in md2


def test_a_tool_result_reads_under_its_calls_seq() -> None:
    """A result is stamped with its call's seq, so `--seq N` shows round trip N alone.

    A result is echoed back by the request one round after the call; stamped with that
    request's seq, a window on the call's round lost the result and a window on the next
    round showed the earlier call too.
    """
    messages = transcript_render.fold_conversation(_OPENAI)
    assert [(t.role, t.seq) for t in messages] == [
        ("system", 1),
        ("user", 1),
        ("assistant", 1),
        ("tool", 1),
        ("assistant", 2),
    ]


def test_a_result_a_forks_first_request_inherits_reads_under_that_request() -> None:
    """A fork's first request carries the parent's calls and results; the results read seq 0.

    `--seq 1` then showed the inherited calls without their results.
    """
    second: dict[str, Any] = _OPENAI[1]
    inherited = [
        {
            "seq": 1,
            "request": {"body": {"messages": second["request"]["body"]["messages"]}},
            "response": second["response"],
        }
    ]
    messages = transcript_render.fold_conversation(inherited)
    assert [(t.role, t.seq) for t in messages] == [
        ("system", 1),
        ("user", 1),
        ("assistant", 1),
        ("tool", 1),
        ("assistant", 1),
    ]


def test_provider_retry_does_not_duplicate_history() -> None:
    """A retry after a transient 5xx re-sending the identical message list is not a restart.

    It printed a false 'context summarized' marker and the entire history twice.
    """
    error_attempt = {
        "seq": 2,
        "request": _OPENAI[1]["request"],
        "response": {"status": 502, "body": "Bad Gateway"},
    }
    retry = {**_OPENAI[1], "seq": 3}
    messages = transcript_render.fold_conversation([_OPENAI[0], error_attempt, retry])
    assert [t.role for t in messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert not any(t.role == "marker" for t in messages)


def test_shorter_request_replays_without_inventing_a_restart() -> None:
    """Neither a shorter request nor its text establishes that the harness summarized it."""
    transcripts = [
        *_OPENAI,
        {
            "seq": 3,
            "request": {
                "body": {
                    "messages": [
                        {"role": "system", "content": "SYSTEM PROMPT"},
                        {"role": "user", "content": "<summary of earlier work>"},
                    ]
                }
            },
            "response": {
                "body": {"choices": [{"message": {"role": "assistant", "content": "resumed"}}]}
            },
        },
    ]
    messages = transcript_render.fold_conversation(transcripts)
    assert not any(t.role == "marker" for t in messages)
    assert [m.text for m in messages[-2:]] == ["<summary of earlier work>", "resumed"]


def test_transcript_restarts_follow_the_next_driving_call_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A retry shares the first attempt's id; a missing attempt cannot move a marker forward."""
    from agent6.ui.cli import sessions_transcript

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "st"))
    tdir = paths.state_dir(tmp_path) / "sessions" / "runs" / "restart" / "transcripts"
    tdir.mkdir(parents=True)
    call = {"type": "model.call", "actor": "worker"}
    events = [
        {**call, "model_call_id": "a"},
        {"type": "compact.cleared"},
        {**call, "actor": "helper:summarizer", "model_call_id": "side"},
        {**call, "model_call_id": "b"},
        {"type": "compact.summarize.done"},
        {**call, "model_call_id": "c"},
        {"type": "compact.cleared"},
        {**call, "model_call_id": "missing"},
        {"type": "compact.summarize.done"},
        call,
        {"type": "compact.refused"},
        {**call, "model_call_id": "d"},
    ]
    (tdir.parent / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    for seq, identity in enumerate(("a", "side", "b", "b", "c", "d"), 1):
        record = {
            "seq": seq,
            "actor": "worker" if identity != "side" else "helper:summarizer",
            "model_call_id": identity,
            "outcome": "failed" if seq == 3 else "completed",
            "request": {"body": {"messages": [{"role": "user", "content": f"input {identity}"}]}},
        }
        (tdir / f"{seq}.json").write_text(json.dumps(record))

    def render(window: str) -> str:
        assert (
            sessions_transcript.cmd_transcript(
                "restart", as_json=False, no_thinking=False, tools="both", seq=window
            )
            == 0
        )
        return capsys.readouterr().out

    text = render("")
    assert [line for line in text.splitlines() if line.startswith("---")] == [
        "--- context cleared ---",
        "--- call 3: failed ---",
        "--- context summarized ---",
    ]
    assert text.count("input b") == 1
    assert "context cleared" in render("3")
    assert "context summarized" in render("5")
    assert "input c" in render("5")


def test_transcript_marks_a_cold_start_truncate(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cold resume that truncated the history replayed the kept messages with no marker."""
    from agent6.ui.cli import sessions_transcript

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "st"))
    tdir = paths.state_dir(tmp_path) / "sessions" / "runs" / "cold" / "transcripts"
    tdir.mkdir(parents=True)
    call = {"type": "model.call", "actor": "worker"}
    events = [
        {**call, "model_call_id": "a"},
        {"type": "compact.cold_start", "action": "drop"},
        {**call, "model_call_id": "b"},
        {"type": "compact.cold_start", "action": "truncate"},
        {**call, "model_call_id": "c"},
    ]
    (tdir.parent / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    # The truncated request is shorter than the one before it.
    requests = {"a": ["input a"], "b": ["input a", "input b"], "c": ["input c"]}
    for seq, identity in enumerate("abc", 1):
        messages = [{"role": "user", "content": text} for text in requests[identity]]
        record = {
            "seq": seq,
            "actor": "worker",
            "model_call_id": identity,
            "outcome": "completed",
            "request": {"body": {"messages": messages}},
        }
        (tdir / f"{seq}.json").write_text(json.dumps(record))
    assert (
        sessions_transcript.cmd_transcript(
            "cold", as_json=False, no_thinking=False, tools="both", seq=""
        )
        == 0
    )
    text = capsys.readouterr().out
    assert [line for line in text.splitlines() if line.startswith("---")] == [
        "--- context truncated ---"
    ]
    assert text.index("input b") < text.index("context truncated") < text.index("input c")


_BARE_ELIDED_A = (
    "<elided by context compaction: the result of read_file a.py was replaced"
    " with this short marker to keep the loop's cumulative input bounded. If"
    " you still need it, re-read only the part you need (read_file with a"
    " targeted offset/limit); do not re-issue the identical call.>"
)
_GIST_ELIDED_A = (
    "<elided by context compaction (distilled): the result of read_file a.py"
    " was replaced by this distilled gist; if the gist is not enough, re-read"
    " only the part you need (read_file with a targeted offset/limit).\n"
    "gist: R01 headers under 80 chars>"
)


def _anthropic_followup(elided_content: str) -> dict[str, Any]:
    """A seq-3 anthropic call whose old tool_result was mutated in place to a placeholder."""
    return {
        "seq": 3,
        "request": {
            "body": {
                "system": "SYSTEM PROMPT",
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "do X"}]},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "u1",
                                "name": "read_file",
                                "input": {"path": "a.py"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "u1",
                                "content": elided_content,
                            }
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": "all done"}]},
                    {"role": "user", "content": [{"type": "text", "text": "next step"}]},
                ],
            }
        },
        "response": {"body": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}},
    }


def test_tier1_elision_shows_marker_with_identity() -> None:
    """The conversation view says when a later request elided an old tool_result."""
    messages = transcript_render.fold_conversation(
        [*_ANTHROPIC, _anthropic_followup(_BARE_ELIDED_A)]
    )
    markers = [t for t in messages if t.role == "marker"]
    assert len(markers) == 1
    assert "elided 1 older tool result" in markers[0].text
    assert "read_file a.py" in markers[0].text
    # The original result stays displayed; history is not re-printed.
    assert sum(1 for t in messages if t.text == "FULL FILE CONTENTS") == 1
    assert messages[-1].text == "ok"


def test_tier1_elision_marker_flags_kept_gists() -> None:
    messages = transcript_render.fold_conversation(
        [*_ANTHROPIC, _anthropic_followup(_GIST_ELIDED_A)]
    )
    markers = [t for t in messages if t.role == "marker"]
    assert len(markers) == 1
    assert "read_file a.py (distilled gist kept)" in markers[0].text


def test_tier1_elision_marker_openai_shape() -> None:
    followup = {
        "seq": 3,
        "request": {
            "body": {
                "messages": [
                    {"role": "system", "content": "SYSTEM PROMPT"},
                    {"role": "user", "content": "do X"},
                    {
                        "role": "assistant",
                        "content": "working on it",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                            }
                        ],
                    },
                    {"role": "tool", "content": _BARE_ELIDED_A, "tool_call_id": "c1"},
                    {"role": "assistant", "content": "all done"},
                    {"role": "user", "content": "next"},
                ]
            }
        },
        "response": {"body": {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}},
    }
    messages = transcript_render.fold_conversation([*_OPENAI, followup])
    markers = [t for t in messages if t.role == "marker"]
    assert len(markers) == 1
    assert "elided 1 older tool result" in markers[0].text
    assert "read_file a.py" in markers[0].text


def test_gist_demotion_is_not_reported_as_a_fresh_elision() -> None:
    """A gist decaying to the bare marker draws no second 'elided' marker."""
    seq4 = _anthropic_followup(_BARE_ELIDED_A)
    seq4["seq"] = 4
    messages = transcript_render.fold_conversation(
        [*_ANTHROPIC, _anthropic_followup(_GIST_ELIDED_A), seq4]
    )
    markers = [t for t in messages if t.role == "marker"]
    assert len(markers) == 1  # the original gist elision only
    assert "distilled gist kept" in markers[0].text


def test_second_same_identity_elision_in_a_later_pass_is_counted() -> None:
    """Two results of the same call identity elided in two passes are both counted.

    An identity set would see the second as already reported and under-count.
    """
    both = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "u1", "content": "FULL A"},
            {"type": "tool_result", "tool_use_id": "u2", "content": "FULL A COPY"},
        ],
    }
    assistant = {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "u1", "name": "read_file", "input": {"path": "a.py"}},
            {"type": "tool_use", "id": "u2", "name": "read_file", "input": {"path": "a.py"}},
        ],
    }
    task = {"role": "user", "content": [{"type": "text", "text": "do X"}]}

    def call(seq: int, msgs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "seq": seq,
            "request": {"body": {"system": "S", "messages": msgs}},
            "response": {
                "body": {"role": "assistant", "content": [{"type": "text", "text": f"t{seq}"}]}
            },
        }

    one_elided = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "u1", "content": _BARE_ELIDED_A},
            {"type": "tool_result", "tool_use_id": "u2", "content": "FULL A COPY"},
        ],
    }
    both_elided = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "u1", "content": _BARE_ELIDED_A},
            {"type": "tool_result", "tool_use_id": "u2", "content": _BARE_ELIDED_A},
        ],
    }
    grow = {"role": "user", "content": [{"type": "text", "text": "next"}]}
    messages = transcript_render.fold_conversation(
        [
            call(1, [task, assistant, both]),
            call(2, [task, assistant, one_elided, grow]),
            call(3, [task, assistant, both_elided, grow, grow]),
        ]
    )
    markers = [t.text for t in messages if t.role == "marker"]
    assert len(markers) == 2
    assert "elided 1 older tool result" in markers[0]
    assert "elided 1 older tool result" in markers[1]  # the second copy, counted


def test_elision_marker_prefix_matches_the_compaction_placeholder() -> None:
    """The renderer detects placeholders by prefix, pinned without a viewmodel-to-harness import."""
    assert transcript_render.ELISION_MARKER_PREFIX == compaction_elision.ELISION_PREFIX


def test_load_transcripts_sorted_by_seq(tmp_path: pathlib.Path) -> None:
    d = tmp_path / "transcripts"
    d.mkdir()
    (d / "20260101T2-000002.json").write_text(json.dumps({"seq": 2, "x": "b"}), encoding="utf-8")
    (d / "20260101T1-000001.json").write_text(json.dumps({"seq": 1, "x": "a"}), encoding="utf-8")
    (d / "bad.json").write_text("{not json", encoding="utf-8")  # skipped, not fatal
    loaded = transcript_render.load_transcripts(d)
    assert [t["seq"] for t in loaded] == [1, 2]
    assert transcript_render.load_transcripts(tmp_path / "nope") == []


def test_cmd_transcript_end_to_end(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 sessions transcript <run>` folds the run's transcripts; --json is the raw escape."""
    from agent6.ui.cli import sessions_transcript

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "st"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    tdir = paths.state_dir(repo) / "sessions" / "runs" / "my-run" / "transcripts"
    tdir.mkdir(parents=True)
    (tdir.parent / "logs.jsonl").write_text("{}\n", encoding="utf-8")
    (tdir / "20260101-000001.json").write_text(json.dumps(_OPENAI[0]), encoding="utf-8")
    (tdir / "20260101-000002.json").write_text(json.dumps(_OPENAI[1]), encoding="utf-8")

    rc = sessions_transcript.cmd_transcript(
        "my-run", as_json=False, no_thinking=False, tools="both", seq=""
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Transcript: my-run" in out and "-> read_file(" in out and "FULL FILE CONTENTS" in out

    rc_json = sessions_transcript.cmd_transcript(
        "my-run", as_json=True, no_thinking=False, tools="both", seq="2"
    )
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert [t["seq"] for t in data] == [2]  # --seq windowed the raw transcripts

    assert (
        sessions_transcript.cmd_transcript(
            "nope", as_json=False, no_thinking=False, tools="both", seq=""
        )
        == 2
    )


@pytest.fixture
def four_calls(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session `four` of three worker calls and, after them, a reviewer's: calls 1 to 4."""
    monkeypatch.chdir(tmp_path)
    tdir = paths.state_dir(tmp_path) / "sessions" / "runs" / "four" / "transcripts"
    tdir.mkdir(parents=True)
    (tdir.parent / "logs.jsonl").write_text('{"type": "session.start", "mode": "run"}\n')
    for seq, actor in enumerate(("worker", "worker", "worker", "reviewer:1"), 1):
        asked = [{"role": "user", "content": f"input {n}"} for n in range(1, seq + 1)]
        record = {"seq": seq, "actor": actor, "request": {"body": {"messages": asked}}}
        (tdir / f"{seq}.json").write_text(json.dumps(record))


@pytest.mark.parametrize(
    ("seq", "as_json", "said"),
    [
        ("99", False, "no call 99 in session four; its calls run from 1 to 3"),
        ("99", True, "no call 99 in session four; its calls run from 1 to 4"),
        ("90-99", False, "no calls 90-99 in session four; its calls run from 1 to 3"),
        ("90-99", True, "no calls 90-99 in session four; its calls run from 1 to 4"),
        # The text form shows no reviewer's call.
        ("4", False, "no call 4 in session four; its calls run from 1 to 3"),
    ],
)
def test_a_seq_window_that_holds_no_call_is_an_error(
    four_calls: None, capsys: pytest.CaptureFixture[str], seq: str, as_json: bool, said: str
) -> None:
    """The text form printed a title alone and `--json` printed `[]`, both with exit code 0."""
    argv = ["sessions", "transcript", "four", "--seq", seq, *(["--json"] if as_json else [])]
    assert entry.main(argv) == 2
    assert capsys.readouterr() == ("", f"ERROR: {said}\n")


@pytest.mark.parametrize(
    ("seq", "as_json", "shown"),
    [
        ("2", False, [2]),
        ("2", True, [2]),
        ("3-99", False, [3]),
        ("3-99", True, [3, 4]),
        ("4", True, [4]),
    ],
)
def test_a_seq_window_prints_the_calls_that_it_holds(
    four_calls: None, capsys: pytest.CaptureFixture[str], seq: str, as_json: bool, shown: list[int]
) -> None:
    """A window that reaches past the last call still shows the calls inside it."""
    argv = ["sessions", "transcript", "four", "--seq", seq, *(["--json"] if as_json else [])]
    assert entry.main(argv) == 0
    out = capsys.readouterr().out
    if as_json:
        assert [record["seq"] for record in json.loads(out)] == shown
    else:
        assert re.findall(r"^input (\d)$", out, re.MULTILINE) == [str(n) for n in shown]


def test_cmd_transcript_latest_uses_log_activity_not_dir_touch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.ui.cli import sessions_transcript

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "st"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runs = paths.state_dir(repo) / "sessions" / "runs"
    for name in ("older-run", "newer-run"):
        tdir = runs / name / "transcripts"
        tdir.mkdir(parents=True)
        (tdir / "20260101-000001.json").write_text(json.dumps(_OPENAI[0]), encoding="utf-8")
        (runs / name / "logs.jsonl").write_text('{"type":"session.start"}\n', encoding="utf-8")
    os.utime(runs / "older-run" / "logs.jsonl", (100, 100))
    os.utime(runs / "newer-run" / "logs.jsonl", (1000, 1000))
    process.register_frontend(runs / "older-run", 12345)

    assert (
        sessions_transcript.cmd_transcript(
            "", as_json=True, no_thinking=False, tools="both", seq=""
        )
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)[0]["seq"] == 1
    assert "newer-run" in captured.err


def test_history_transcript_skips_sessions_without_a_transcripts_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Transcript selection skips a newer session without a transcripts directory."""
    from agent6.ui.cli import sessions_transcript

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "st"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runs = paths.state_dir(repo) / "sessions" / "runs"
    tdir = runs / "older-with-transcripts" / "transcripts"
    tdir.mkdir(parents=True)
    (tdir / "20260101-000001.json").write_text(json.dumps(_OPENAI[0]), encoding="utf-8")
    (tdir.parent / "logs.jsonl").write_text("{}\n", encoding="utf-8")
    os.utime(tdir.parent / "logs.jsonl", (100, 100))
    # A newer session without a transcripts directory is not a candidate.
    newest = runs / "newest-without-transcripts"
    newest.mkdir()
    (newest / "logs.jsonl").write_text('{"type":"session.start"}\n', encoding="utf-8")
    os.utime(newest / "logs.jsonl", (2000, 2000))

    assert (
        sessions_transcript.cmd_transcript(
            "", as_json=True, no_thinking=False, tools="both", seq=""
        )
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)[0]["seq"] == 1
    assert "older-with-transcripts" in captured.err


def test_streamed_openai_response_without_a_role_is_the_assistant() -> None:
    """A streamed OpenAI message with no "role" key renders as the assistant message it is.

    Fallen through to the generic branch, the model's words printed under '## user', tool_calls
    and reasoning were dropped, and every later result went unlabelled.
    """
    streamed = [
        {
            "seq": 1,
            "request": {"body": {"messages": [{"role": "user", "content": "do X"}]}},
            "response": {
                "body": {
                    "choices": [
                        {
                            "message": {  # no "role" -- exactly what _call_streaming records
                                "content": "working on it",
                                "reasoning_content": "let me think",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": '{"path":"a.py"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            },
        },
        {
            "seq": 2,
            "request": {
                "body": {
                    "messages": [
                        {"role": "user", "content": "do X"},
                        {
                            "role": "assistant",
                            "content": "working on it",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path":"a.py"}',
                                    },
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "c1", "content": "FULL FILE CONTENTS"},
                    ]
                }
            },
            "response": {"body": {"choices": [{"message": {"content": "all done"}}]}},
        },
    ]
    messages = transcript_render.fold_conversation(streamed)
    assert [t.role for t in messages] == ["user", "assistant", "tool", "assistant"]
    a1 = messages[1]
    assert a1.thinking == "let me think"
    assert a1.tool_calls and a1.tool_calls[0][0] == "read_file"
    assert messages[2].tool_name == "read_file"  # the call id resolved to a name
    md = transcript_render.render_markdown(messages, session_id="r1", show_thinking=True)
    assert "## assistant" in md and "-> read_file(" in md


def test_a_compaction_side_call_is_not_a_conversation_message(tmp_path: pathlib.Path) -> None:
    """A compaction request does not restart the worker's conversation.

    The gist distiller and the tier-2 summarizer share the sink; the fold printed a phantom
    "context summarized" marker and rendered the scratch prompt as a user message.
    """
    import json

    d = tmp_path / "transcripts"
    d.mkdir()

    def rec(seq: int, actor: str, msgs: list[dict[str, object]], reply: str) -> None:
        (d / f"2026-{seq:06d}.json").write_text(
            json.dumps(
                {
                    "seq": seq,
                    "actor": actor,
                    "request": {"url": "", "headers": {}, "body": {"messages": msgs}},
                    "response": {
                        "status": 200,
                        "body": {"content": [{"type": "text", "text": reply}]},
                    },
                }
            ),
            encoding="utf-8",
        )

    def u(text: str) -> dict[str, object]:
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def a(text: str) -> dict[str, object]:
        return {"role": "assistant", "content": [{"type": "text", "text": text}]}

    rec(1, "worker", [u("TASK: fix the parser"), a("reading"), u("tool result")], "on it")
    rec(2, "helper:summarizer", [u("=== FILE a.py ===")], "a.py: the parser")  # the distiller
    rec(
        3,
        "worker",
        [u("TASK: fix the parser"), a("reading"), u("tool result"), a("on it"), u("next")],
        "done",
    )

    messages = transcript_render.fold_conversation(transcript_render.load_transcripts(d))
    body = "\n".join(f"{t.role}:{t.text}" for t in messages)
    assert "context summarized" not in body, "a restart that never happened"
    assert "=== FILE a.py ===" not in body, "the side-call's scratch prompt became a message"
    assert body.count("reading") == 1, "the history was re-emitted behind the side-call"


def test_the_conversation_actor_is_the_driving_provider_not_always_worker(
    tmp_path: pathlib.Path,
) -> None:
    """A plan keeps planner calls; reviewers speak for their own sessions."""
    import json

    d = tmp_path / "transcripts"
    d.mkdir()
    for seq, actor in ((1, "planner"), (2, "reviewer"), (3, "reviewer:security"), (4, "")):
        (d / f"{seq:06d}.json").write_text(
            json.dumps(
                {
                    "seq": seq,
                    "actor": actor,
                    "request": {"url": "", "headers": {}, "body": {"messages": []}},
                    "response": {"status": 200, "body": {}},
                }
            ),
            encoding="utf-8",
        )

    records = transcript_render.load_transcripts(d)
    kept = [t["actor"] for t in records if transcript_render.drives_conversation(t, mode="plan")]
    assert "planner" in kept, "a plan run lost its whole conversation"
    assert "" in kept, "an unlabeled transcript belongs to the driver"
    assert "reviewer" not in kept and "reviewer:security" not in kept
    assert all(
        transcript_render.drives_conversation(t, mode="reviewer")
        for t in records
        if t["actor"].startswith("reviewer")
    )


def test_load_transcripts_stays_raw_for_the_json_dump(tmp_path: pathlib.Path) -> None:
    """`sessions transcript --json` keeps every actor; the actor filter is the conversation fold's.

    It is the one CLI surface for a side call's actual request and response.
    """
    import json

    d = tmp_path / "transcripts"
    d.mkdir()
    for seq, actor in ((1, "worker"), (2, "reviewer"), (3, "reviewer:security")):
        (d / f"{seq:06d}.json").write_text(
            json.dumps(
                {
                    "seq": seq,
                    "actor": actor,
                    "request": {"url": "", "headers": {}, "body": {"messages": []}},
                    "response": {"status": 200, "body": {}},
                }
            ),
            encoding="utf-8",
        )
    assert [t["actor"] for t in transcript_render.load_transcripts(d)] == [
        "worker",
        "reviewer",
        "reviewer:security",
    ]


def test_a_replayed_message_stripped_of_its_id_is_not_printed_twice() -> None:
    """A message item's echo without its id, status and phase is the same message, not a repeat.

    Compared whole, every assistant message printed twice.
    """
    import json

    transcripts = json.loads(json.dumps(_RESPONSES))
    recorded = transcripts[0]["response"]["body"]["output"][1]
    recorded.update({"id": "msg_1", "status": "completed", "phase": "commentary"})
    recorded["content"][0].update({"annotations": [], "logprobs": []})
    messages = transcript_render.fold_conversation(transcripts)
    assert [(t.role, t.seq) for t in messages] == [
        ("system", 1),
        ("user", 1),
        ("assistant", 1),
        ("tool", 1),
        ("assistant", 2),
    ]
    assert transcript_render.render_markdown(messages, session_id="s").count("working on it") == 1


def test_a_transcript_whose_seq_is_not_a_number_is_kept_and_marked(tmp_path: pathlib.Path) -> None:
    """A non-integer `seq` orders as 0, reaches `--json` verbatim, and the fold says so."""
    tdir = tmp_path / "transcripts"
    tdir.mkdir()
    (tdir / "0000001.json").write_text(
        json.dumps({"seq": "notanumber", "actor": "worker", "request": {}, "response": {}}),
        encoding="utf-8",
    )
    (tdir / "0000002.json").write_text(
        json.dumps({"seq": 2, "actor": "worker", "request": {}, "response": {}}),
        encoding="utf-8",
    )
    loaded = transcript_render.load_transcripts(tdir)
    assert [t["seq"] for t in loaded] == ["notanumber", 2]
    marks = [t.text for t in transcript_render.fold_conversation(loaded) if t.role == "marker"]
    assert any("unreadable seq 'notanumber'" in m for m in marks)


def test_two_text_blocks_in_one_message_render_as_two_paragraphs() -> None:
    """A message's text blocks keep the providers' blank line, a paragraph break in Markdown."""
    anthropic = [
        {
            "seq": 1,
            "request": {
                "body": {
                    "system": "S",
                    "messages": [{"role": "user", "content": [{"type": "text", "text": "do X"}]}],
                }
            },
            "response": {
                "body": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "First message."},
                        {"type": "thinking", "thinking": "hm"},
                        {"type": "text", "text": "Second message."},
                    ],
                }
            },
        }
    ]
    responses = [
        {
            "seq": 1,
            "request": {
                "body": {
                    "instructions": "S",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "do X"}],
                        }
                    ],
                }
            },
            "response": {
                "body": {
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "First message."}],
                        },
                        {
                            "type": "reasoning",
                            "id": "rs_1",
                            "summary": [{"type": "summary_text", "text": "hm"}],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Second message."}],
                        },
                    ],
                    "status": "end_message",
                }
            },
        }
    ]
    for data in (anthropic, responses):
        message = next(
            t for t in transcript_render.fold_conversation(data) if t.role == "assistant"
        )
        assert message.text == "First message.\n\nSecond message."


def test_a_message_whose_content_the_flags_hide_prints_no_heading(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions transcript --tools none` printed a bare heading for every tool-only message."""
    from agent6.ui.cli import entry

    transcripts = json.loads(json.dumps(_OPENAI))
    first = transcripts[0]["response"]["body"]["choices"][0]["message"]
    first["content"] = ""
    del first["reasoning_content"]
    transcripts[1]["request"]["body"]["messages"][2]["content"] = ""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "st"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    tdir = paths.state_dir(repo) / "sessions" / "runs" / "my-run" / "transcripts"
    tdir.mkdir(parents=True)
    (tdir.parent / "logs.jsonl").write_text("{}\n", encoding="utf-8")
    for t in transcripts:
        (tdir / f"20260101-00000{t['seq']}.json").write_text(json.dumps(t), encoding="utf-8")

    assert entry.main(["sessions", "transcript", "my-run", "--tools", "none"]) == 0
    out = capsys.readouterr().out
    assert "## assistant  (seq 1)" not in out
    assert "## assistant  (seq 2)\nall done" in out

    assert entry.main(["sessions", "transcript", "my-run"]) == 0
    assert "## assistant  (seq 1)\n-> read_file(" in capsys.readouterr().out


_DEEP = "[" * 100_000 + "]" * 100_000


def test_a_call_whose_arguments_nest_deeply_renders_as_its_text(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions transcript` crashed with RecursionError on a call's 100,000-deep arguments."""
    from agent6.ui.cli import entry

    arguments = '{"path": ' + _DEEP + "}"
    transcript = json.loads(json.dumps(_OPENAI[0]))
    call = transcript["response"]["body"]["choices"][0]["message"]["tool_calls"][0]
    call["function"]["arguments"] = arguments
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "st"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    tdir = paths.state_dir(repo) / "sessions" / "runs" / "my-run" / "transcripts"
    tdir.mkdir(parents=True)
    (tdir.parent / "logs.jsonl").write_text("{}\n", encoding="utf-8")
    (tdir / "20260101-000001.json").write_text(json.dumps(transcript), encoding="utf-8")

    assert entry.main(["sessions", "transcript", "my-run"]) == 0
    assert f"-> read_file({arguments})" in capsys.readouterr().out


def test_a_response_body_that_nests_deeply_reads_as_no_message() -> None:
    """A recorded response body of 100,000-deep text crashed the fold with RecursionError."""
    attempt = {**_OPENAI[0], "seq": 2, "response": {"body": _DEEP}}

    messages = transcript_render.fold_conversation([attempt])

    assert [m.role for m in messages] == ["system", "user"]
