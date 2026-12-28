# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A reply that the output cap or the context window cut off is never a finish.

The model hears which limit it reached and goes on; its complete tool calls run as in any reply.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6 import directive, kinds, paths
from agent6.harness import (
    loop_conversation,
    loop_drive,
    loop_snapshot,
    operator_bridge,
    provider_call,
    quiet_turns,
)
from agent6.harness.compaction import driver, elision
from agent6.providers import provider_types
from agent6.sessions import completion, event_log
from agent6.ui.cli import entry
from tests import child_env, provider_endpoint
from tests.unit import test_compaction_writers as compaction_env
from tests.unit import test_harness as harness_env
from tests.unit import test_reviewer_session as reviewer_env
from tests.unit import test_went_quiet_nudge as quiet_env
from tests.unit.turn_context import turn_context

_LIMITS = {
    "length": "output limit",
    "max_tokens": "output limit",
    "model_context_window_exceeded": "context window limit",
}
_STOPS = pytest.mark.parametrize("stop", _LIMITS)
_KEPT = (
    " Its text is kept. If your next reply in this execution is complete, with text and no tool"
    " call, agent6 joins all kept texts and the new text in order, one blank line apart."
)
_NOT_RUN = " The tool call that the limit cut off did not run."
_THINKING = {"type": "thinking", "thinking": "x" * 40}
_DONE = quiet_env._resp_text("done")


def _cut(text: str = "", stop: str = "length", **fields: Any) -> provider_types.ProviderResponse:
    """Return a reply that a limit cut off, with no complete tool call."""
    content = [{"type": "text", "text": text}] if text else []
    reply = dataclasses.replace(quiet_env._resp_text(text), raw={"content": content})
    return dataclasses.replace(reply, stop_reason=stop, output_tokens=900, **fields)


def _call(name: str, stop: str = "tool_use", **arguments: Any) -> provider_types.ProviderResponse:
    """Return a reply that holds one complete tool call."""
    return dataclasses.replace(quiet_env._resp_with_tool(name, arguments), stop_reason=stop)


def _notice(stop: str = "length", said: str = "") -> str:
    """Return the notice after a reply that the stop reason's limit cut off."""
    words = f"Your previous reply reached the {_LIMITS[stop]}.{said}"
    return f'<harness topic="turn">{words}</harness>'


@dataclasses.dataclass(frozen=True, slots=True)
class _Ran:
    """What a scripted execution did.

    Attributes:
        result: Its end.
        requests: The messages of each request it sent.
        calls: The tool calls it dispatched, each a name with its arguments.
        lines: The lines it logged.
        rows: The rows it journaled.
    """

    result: loop_snapshot.SessionResult
    requests: list[list[dict[str, Any]]]
    calls: list[tuple[str, dict[str, Any]]]
    lines: list[str]
    rows: list[dict[str, Any]]


def _run(
    tmp_path: pathlib.Path,
    *replies: provider_types.ProviderResponse,
    nudges: int = 2,
    **kwargs: Any,
) -> _Ran:
    """Drive an execution whose model gives the replies in order."""
    repo = tmp_path / "repo"
    quiet_env._init_repo(repo)
    provider = mock.MagicMock()
    provider.call.side_effect = replies
    log = tmp_path / "logs.jsonl"
    events = kwargs.pop("events", None) or event_log.EventSink(log)
    wf = quiet_env._build_wf(repo, provider, events=events, **kwargs)
    quiet_env._knobs(wf, went_quiet_max_nudges=nudges)
    lines: list[str] = []
    wf.logger = lines.append
    result = wf.run("do something")
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    requests = [call.kwargs["messages"] for call in provider.call.call_args_list]
    dispatcher: Any = wf.dispatcher
    calls = [call.args for call in dispatcher.dispatch.call_args_list]
    return _Ran(result, requests, calls, lines, rows)


def _texts(message: dict[str, Any]) -> list[str]:
    """Return the text blocks of a message."""
    return [block["text"] for block in message["content"] if block["type"] == "text"]


def _after_reply(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the model's last reply in a request and the message after it."""
    at = max(i for i, message in enumerate(messages) if message["role"] == "assistant")
    return messages[at : at + 2]


def _notices(messages: list[dict[str, Any]]) -> list[str]:
    """Return every notice about a turn in a request."""
    said = [text for message in messages if message["role"] == "user" for text in _texts(message)]
    return [text for text in said if text.startswith('<harness topic="turn">')]


# --- what the model hears ----------------------------------------------------------------------


@_STOPS
def test_a_cut_reply_with_text_is_no_finish(tmp_path: pathlib.Path, stop: str) -> None:
    """The text alone made it a finish: the run ended as `silent_finish` on half a reply."""
    read = _call("read_file", path="x.txt")
    ran = _run(tmp_path, read, read, read, _cut("I will now  \nedit", stop), _DONE)
    assert (ran.result.completed, ran.result.reason) == (True, "silent_finish")
    reply, after = _after_reply(ran.requests[-1])
    assert reply["content"] == [{"type": "text", "text": "I will now  \nedit"}]
    assert _texts(after) == [_notice(stop, _KEPT)]
    assert _notices(ran.requests[-1]) == [_notice(stop, _KEPT)]


@_STOPS
def test_an_ask_is_not_answered_by_a_cut_reply(tmp_path: pathlib.Path, stop: str) -> None:
    """After two cuts the notice promised two texts, but the answer held three."""
    ran = _run(tmp_path, _cut("One", stop), _cut("Two", stop), _DONE, mode="ask")
    assert (ran.result.completed, ran.result.reason) == (True, "answered")
    assert ran.result.summary == "One\n\nTwo\n\ndone"
    assert len(ran.requests) == 3
    assert _notices(ran.requests[-1]) == [_notice(stop, _KEPT)] * 2


@_STOPS
def test_a_complete_call_of_a_cut_reply_runs_once(tmp_path: pathlib.Path, stop: str) -> None:
    ran = _run(tmp_path, _call("read_file", stop, path="x.txt"), _DONE, mode="ask")
    assert ran.calls == [("read_file", {"path": "x.txt"})]
    _reply, after = _after_reply(ran.requests[1])
    assert [block["type"] for block in after["content"]] == ["tool_result", "text"]
    assert after["content"][0]["tool_use_id"] == "tu1"
    assert _texts(after) == _notices(ran.requests[1]) == [_notice(stop)]


@_STOPS
def test_a_finish_in_a_cut_reply_ends_the_run_as_any_finish(
    tmp_path: pathlib.Path, stop: str
) -> None:
    def ended(name: str, stop: str) -> _Ran:
        (tmp_path / name).mkdir()
        return _run(tmp_path / name, _call("finish_session", stop, summary="All done"))

    whole, cut = ended("whole", "tool_use"), ended("cut", stop)
    assert cut.result == dataclasses.replace(
        whole.result, final_verify_id=cut.result.final_verify_id
    )
    assert (cut.result.reason, cut.result.summary) == ("finish_session", "All done")
    assert len(cut.requests) == 1


@_STOPS
def test_a_cut_call_after_thinking_alone_is_a_cut_reply(tmp_path: pathlib.Path, stop: str) -> None:
    """The starved notice says "no tool call", which is false of a reply whose call was cut."""
    cut = _cut("", stop, cut_call=True)
    cut = dataclasses.replace(cut, raw={"content": [_THINKING]})
    ran = _run(tmp_path, cut, _DONE, mode="ask")
    assert _notices(ran.requests[-1]) == [_notice(stop, _NOT_RUN)]
    assert [message["role"] for message in ran.requests[-1]] == ["user"] * len(ran.requests[-1])
    assert not [row for row in ran.rows if row["type"] == "model.reasoning_starvation"]


@pytest.mark.parametrize(
    ("reply", "said"),
    [
        (_cut("Half"), _KEPT),
        (_cut("Half", cut_call=True), _KEPT + _NOT_RUN),
        (_cut(cut_call=True), _NOT_RUN),
        (_cut(), ""),
        (_call("read_file", "length", path="x.txt"), ""),
        (dataclasses.replace(_call("read_file", "length", path="x.txt"), cut_call=True), _NOT_RUN),
    ],
    ids=[
        "text alone",
        "text with a cut call",
        "a cut call without text",
        "neither text nor a call",
        "a complete call alone",
        "a complete call with a cut call",
    ],
)
def test_the_notice_says_what_agent6_kept_and_what_did_not_run(
    tmp_path: pathlib.Path, reply: provider_types.ProviderResponse, said: str
) -> None:
    """It named the limit alone: the model could not know of the join or of the call not run."""
    ran = _run(tmp_path, reply, _DONE, mode="ask")
    assert _notices(ran.requests[-1]) == [_notice("length", said)]
    assert len(ran.calls) == len(reply.tool_uses)


def test_thinking_alone_on_the_output_cap_is_still_starved(tmp_path: pathlib.Path) -> None:
    ran = _run(tmp_path, quiet_env._starved_resp(), _DONE, mode="ask")
    (notice,) = _notices(ran.requests[-1])
    assert "spent its whole output budget (32768 tokens) on reasoning" in notice


# --- the streak --------------------------------------------------------------------------------

_CUT_SUMMARY = "(the model's reply ended on the output cap with no complete tool call)"
_WINDOW_SUMMARY = (
    "(the model's reply ended at the end of the context window with no complete tool call)"
)
_QUIET_SUMMARY = "(agent emitted no text and no tool_use)"
_QUIET = quiet_env._empty_resp()


@pytest.mark.parametrize(
    ("replies", "nudges", "reason", "summary"),
    [
        ([_cut("a"), _QUIET, _cut("b")], 2, "reply_cut", _CUT_SUMMARY),
        ([_cut("a"), _cut("b"), _QUIET], 2, "went_quiet", _QUIET_SUMMARY),
        ([_cut("a"), quiet_env._starved_resp()], 1, "went_quiet", _QUIET_SUMMARY),
        ([_cut("a")], 0, "reply_cut", _CUT_SUMMARY),
        ([_cut("a", "model_context_window_exceeded")], 0, "reply_cut", _WINDOW_SUMMARY),
        ([_cut(cut_call=True)], 0, "reply_cut", _CUT_SUMMARY),
    ],
    ids=["cut last", "empty last", "starved last", "no nudge", "the window", "a cut call"],
)
def test_one_streak_counts_empty_turns_and_cut_replies(
    tmp_path: pathlib.Path,
    replies: list[provider_types.ProviderResponse],
    nudges: int,
    reason: str,
    summary: str,
) -> None:
    ran = _run(tmp_path, *replies, nudges=nudges)
    assert (ran.result.completed, ran.result.reason) == (False, reason)
    assert ran.result.summary == summary
    assert len(ran.requests) == nudges + 1
    used = [row["nudges_used"] for row in ran.rows if row["type"] == "nudge.went_quiet"]
    assert used == list(range(1, nudges + 1))


def test_a_tool_call_between_cut_replies_refills_the_nudges(tmp_path: pathlib.Path) -> None:
    read = _call("read_file", path="x.txt")
    ran = _run(tmp_path, _cut("a"), read, _cut("b"), _cut("c"), _DONE)
    assert (ran.result.completed, ran.result.reason) == (True, "silent_finish")


def test_a_complete_reply_with_text_refills_the_nudges(tmp_path: pathlib.Path) -> None:
    """An early prose turn is returned to the model, and its text ends the streak."""
    ran = _run(tmp_path, _cut("a"), _DONE, _cut("b"), _DONE, _DONE, nudges=1)
    assert (ran.result.completed, ran.result.reason) == (True, "silent_finish")


def test_cut_replies_keep_the_output_cap_of_a_metric_run() -> None:
    """Empty turns lower it, since the whole cap went to thinking; a cut reply needs the room."""
    state = harness_env._state()
    ctx = turn_context(went_quiet_max_nudges=4)
    for _ in range(2):
        assert quiet_turns.went_quiet(state, ctx, _cut("a"), cut="output_cap") is not None
    wf = harness_env._wf(metric=directive.parse_metric_spec(r"minimize -- score"))
    call = wf.parts.call
    assert loop_drive.worker_max_tokens(wf, state) == call.metric_task_max_tokens
    for _ in range(2):
        assert quiet_turns.went_quiet(state, ctx, _QUIET) is not None
    assert loop_drive.worker_max_tokens(wf, state) == call.per_call_max_tokens


def test_the_log_line_of_a_cut_reply_says_what_cut_it(tmp_path: pathlib.Path) -> None:
    window = "model_context_window_exceeded"
    ran = _run(tmp_path, _cut("a"), _cut("b", window), _QUIET, _DONE, mode="ask", nudges=3)
    assert [line for line in ran.lines if "reply_cut" in line] == [
        "[agent6] LOOP: reply_cut at turn 1: the reply ended on the output cap after 900 output"
        " tokens, with no complete tool call",
        "[agent6] LOOP: reply_cut at turn 2: the reply ended at the end of the context window after"
        " 900 output tokens, with no complete tool call",
    ]
    assert [line for line in ran.lines if "went_quiet at turn" in line] == [
        "[agent6] LOOP: went_quiet at turn 3 - agent emitted no text and no tool_use"
    ]


def test_an_interactive_run_parks_on_a_cut_reply_with_no_nudge_left(
    tmp_path: pathlib.Path,
) -> None:
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    parked: list[str] = []
    events.subscribe(
        lambda row: parked.append(row["reason"]) if row["type"] == "loop.parked" else None
    )
    steers = ["carry on", "exit"]
    bridge = operator_bridge.OperatorBridge(
        steer_requested=lambda: bool(parked) and bool(steers),
        steer_prompt=lambda: steers.pop(0) if steers else None,
    )
    cut = _cut("Half of")
    _run(tmp_path, cut, _DONE, nudges=0, events=events, interactive=True, bridge=bridge)
    assert parked[0] == "reply_cut"


def test_a_standing_goal_goes_on_after_a_cut_reply_with_no_nudge_left() -> None:
    """Its two notices name the end that they replace."""
    curator = mock.MagicMock()
    curator.nodes.return_value = harness_env._standing_nodes()
    curator.cursor.return_value = None
    wf = harness_env._wf(mode="run", curator=curator, budget=None)
    conversation = loop_conversation.Conversation()
    state = harness_env._state()
    for turn in (1, 2):
        reply = _cut("Half of")
        assistant = conversation.assistant(reply.raw["content"])
        ctx = dataclasses.replace(harness_env._ctx(wf, state, turn), went_quiet_max_nudges=0)
        ended = quiet_turns.handle_no_tool_use(wf, reply, assistant, conversation, state, ctx)
        assert ended is None
    goal = (
        '<harness topic="standing">The standing task (b: keep hunting bugs) continues instead of'
        " ending the run (reply_cut)."
    )
    limits = "The budget, turn cap and operator stop still apply.</harness>"
    assert [_texts(message) for message in conversation.to_wire()] == [
        ["Half of"],
        [f"{goal} Ready ordinary tasks take priority. {limits}"],
        ["Half of"],
        [
            f"{goal} Consecutive rounds without a completed tool call: 1. Finish calls and tool"
            f" errors do not count. {limits}"
        ],
    ]


# --- the answer --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("replies", "answer"),
    [
        ([_cut("One\n"), quiet_env._resp_text("\nTwo")], "One\n\nTwo"),
        ([_cut("One"), _cut("Two"), quiet_env._resp_text("Three")], "One\n\nTwo\n\nThree"),
        ([_cut("One"), _cut(), quiet_env._resp_text("Two")], "One\n\nTwo"),
        ([_cut("One"), _call("read_file", path="x.txt"), quiet_env._resp_text("Two")], "Two"),
        (
            [_cut("One"), _call("read_file", "length", path="x.txt"), quiet_env._resp_text("Two")],
            "Two",
        ),
        ([_cut("One"), _QUIET, quiet_env._resp_text("Two")], "Two"),
        ([quiet_env._resp_text("Two\n\nThree")], "Two\n\nThree"),
    ],
    ids=[
        "one cut",
        "two cuts",
        "a cut without text",
        "a tool call between",
        "a cut reply with a call between",
        "an empty reply between",
        "no cut",
    ],
)
def test_an_answer_holds_the_cut_replies_directly_before_it(
    tmp_path: pathlib.Path, replies: list[provider_types.ProviderResponse], answer: str
) -> None:
    """The last part alone read as the whole answer, on stdout and in `transcript.md`."""
    ran = _run(tmp_path, *replies, mode="ask")
    assert (ran.result.reason, ran.result.summary) == ("answered", answer)


def test_a_closing_text_holds_the_cut_replies_directly_before_it(tmp_path: pathlib.Path) -> None:
    """An early prose turn that is returned to the model ends the chain."""
    ran = _run(tmp_path, _cut("One"), _DONE, _DONE, _cut("Two"), quiet_env._resp_text("Three"))
    assert (ran.result.reason, ran.result.summary) == ("silent_finish", "Two\n\nThree")


# --- a bounded session -------------------------------------------------------------------------


def _bounded(
    tmp_path: pathlib.Path, *replies: provider_types.ProviderResponse
) -> tuple[loop_snapshot.SessionResult, completion.CompletionRecord, mock.MagicMock, list[str]]:
    """Drive a reviewer session and return its end, its record, its provider and its log."""
    repo, leaf = tmp_path / "repo", tmp_path / "leaf"
    reviewer_env._init_repo(repo)
    provider = mock.MagicMock()
    provider.call.side_effect = replies
    contract = kinds.ConversationContract(
        system="Review it.", opening="+x", max_turns=5, allowed_tools=("read_file",)
    )
    wf, _dispatcher = reviewer_env._harness(repo, leaf, provider, contract)
    lines: list[str] = []
    wf.logger = lines.append
    result = wf.run("review")
    record = completion.read_completion(leaf)
    assert record is not None
    return result, record, provider, lines


@_STOPS
def test_a_bounded_session_ends_at_once_on_a_cut_reply(tmp_path: pathlib.Path, stop: str) -> None:
    """It ended as `answered`, so its half reply counted as the answer."""
    text = '{"findings": []}'
    result, record, provider, lines = _bounded(tmp_path, _cut(text, stop), _DONE)
    assert (result.completed, result.reason, result.summary) == (False, "reply_cut", text)
    assert (record.text, record.stop_reason) == (text, "reply_cut")
    assert (record.response_stop_reason, record.asked_for_tools) == (stop, False)
    assert provider.call.call_count == 1
    assert lines[-1] == "[agent6] LOOP: reply_cut at turn 1"


def test_a_bounded_session_goes_on_after_a_complete_call_of_a_cut_reply(
    tmp_path: pathlib.Path,
) -> None:
    read = _call("read_file", "length", path="README.md")
    result, record, provider, _lines = _bounded(tmp_path, read, _DONE)
    assert (result.reason, record.text) == ("answered", "done")
    _reply, after = _after_reply(provider.call.call_args.kwargs["messages"])
    assert [block["type"] for block in after["content"]] == ["tool_result", "text"]
    assert _texts(after) == [_notice()]


# --- a side call -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "stop", "gists"),
    [
        ("a.py: parses\nb.py: wri", "end_turn", {"a.py": "parses", "b.py": "wri"}),
        ("a.py: parses\nb.py: wri", "length", {"a.py": "parses"}),
        ("a.py: parses\nb.py: wri", "model_context_window_exceeded", {"a.py": "parses"}),
        ("a.py: parses\nb.py: writes\n", "length", {"a.py": "parses", "b.py": "writes"}),
        ("a.py: par", "length", {}),
    ],
    ids=["whole", "the cap", "the window", "cut after a line", "one line"],
)
def test_a_cut_gist_reply_loses_its_unfinished_line(
    text: str, stop: str, gists: dict[str, str]
) -> None:
    helper = compaction_env.Writer(compaction_env.response(text, stop_reason=stop))
    context = compaction_env.context(helper, helper, [])
    files = tuple(elision.GistRequest(path=path, content="x") for path in ("a.py", "b.py"))
    assert driver.distill_gists(context, files) == gists


# --- over HTTP ---------------------------------------------------------------------------------


def test_the_worker_continues_after_a_cut_messages_call(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The open call made the worker send the same request again instead of the limit notice."""
    work = tmp_path / "work"
    child_env.init_repo(work)
    monkeypatch.chdir(work)
    capture = pathlib.Path(__file__).with_name("data") / "anthropic-cut-tool-after-text.sse"
    with provider_endpoint.serve(capture.read_text(encoding="utf-8")) as (url, calls):
        config = paths.global_config_path()
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(
            f'[providers.anthropic]\nbackend = "anthropic"\nbase_url = "{url}"\n'
            'auth_style = "none"\n'
            '[models.default]\nmodel = "anthropic/claude-haiku-5-5"\n'
            '[sandbox]\nisolation = "none"\nrun_commands = "deny"\n'
            '[review]\nwhen = "never"\n[harness]\nwent_quiet_max_nudges = 1\nmax_turns = 4\n',
            encoding="utf-8",
        )
        with mock.patch.object(
            provider_call.ProviderCaller, "_wait", side_effect=AssertionError("retry")
        ):
            assert entry.main(["run", "--session-id", "s-AAAAAA", "Write numbers.txt"]) == 1
    first, second = [body for body in calls if body]
    assert "apply_edit" in {tool["name"] for tool in first["tools"]}
    reply, after = _after_reply(second["messages"])
    assert _texts(reply) == ["I'll write the file in\")."]
    assert _texts(after) == [_notice("max_tokens", _KEPT + _NOT_RUN)]
    assert not (work / "numbers.txt").exists()


def test_a_cut_edit_written_into_the_text_changes_no_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The edit ran with the part of its new text that had arrived."""
    home, work = tmp_path / "home", tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("alpha\n", encoding="utf-8")
    child_env.git(work, "init", "-q", "-b", "main")
    child_env.git(work, "config", "user.email", "t@example.com")
    child_env.git(work, "config", "user.name", "t")
    child_env.git(work, "add", "notes.txt")
    child_env.git(work, "commit", "-qm", "base")
    for name, path in (("CONFIG", ".config"), ("STATE", ".local/state")):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(home / path))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "1")
    monkeypatch.chdir(work)
    text = (
        "<function=apply_edit><parameter=path>notes.txt</parameter>"
        "<parameter=old_string>alpha</parameter><parameter=new_string>be"
    )
    frame = {
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 9},
    }
    with provider_endpoint.serve([frame]) as (url, calls):
        config = paths.global_config_path()
        config.parent.mkdir(parents=True)
        config.write_text(
            f'[providers.stub]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
            '[models.default]\nmodel = "stub/m"\n'
            '[sandbox]\nisolation = "none"\nrun_commands = "deny"\n'
            '[review]\nwhen = "never"\n[harness]\nwent_quiet_max_nudges = 1\nmax_turns = 4\n',
            encoding="utf-8",
        )
        assert entry.main(["run", "--session-id", "s-AAAAAA", "Edit notes.txt"]) == 1
    assert (work / "notes.txt").read_text(encoding="utf-8") == "alpha\n"
    first, second = [body for body in calls if body]  # a request for the model list has none
    assert "apply_edit" in {tool["function"]["name"] for tool in first["tools"]}
    reply, after = _after_reply(second["messages"])
    assert reply["content"] == text
    assert after["content"] == _notice("length", _KEPT + _NOT_RUN)
    (session,) = (paths.state_dir(work) / "sessions" / "runs").iterdir()
    rows = [json.loads(line) for line in (session / "logs.jsonl").read_text().splitlines()]
    assert not [row for row in rows if row["type"] == "tool.call"]
    (stop,) = [row for row in rows if row["type"] == "session.stop"]
    assert (stop["reason"], stop["summary"]) == ("reply_cut", _CUT_SUMMARY)
