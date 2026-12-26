# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Drive the `anthropic` route against an endpoint that checks signed thinking as the API does.

A change to the text before a signed thinking block ends no call, and a worker turn may use the
model's maximum output. The endpoint is `provider_endpoint.messages`, a stand-in: what passes
against it proves nothing about the real API.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import subprocess
import sys
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from agent6 import budget, paths
from agent6.app import conversation_state, role_providers, undo
from agent6.config import model as config_model
from agent6.providers import (
    anthropic,
    provider_calls,
    provider_types,
    request_headers,
)
from agent6.sessions import event_log, ipc_approvals
from agent6.ui import directive_actions
from tests import launch_env, provider_endpoint
from tests.unit import test_session_role as roles
from tests.unit.test_session_role import repo  # noqa: F401  # fixture

_KEY = "sk-test-0123456789"
_DROP = {"prefix_mismatch_behavior": "drop_block"}
_STREAMED = pytest.mark.parametrize("streamed", [False, True], ids=["plain", "streamed"])


def _provider(url: str, **fields: Any) -> anthropic.AnthropicProvider:
    options: dict[str, Any] = {"model": "claude-sonnet-5-6", "effort": "high", **fields}
    return anthropic.AnthropicProvider(api_key=_KEY, base_url=url, **options)


def _say(text: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _ask(
    provider: provider_calls.Provider,
    messages: list[dict[str, Any]],
    *,
    streamed: bool,
    context: request_headers.RequestContext | None = None,
    **options: Any,
) -> provider_types.ProviderResponse:
    return provider.call(
        system="s",
        messages=messages,
        text_delta_callback=(lambda _piece: None) if streamed else None,
        context=context,
        **options,
    )


def _changed(provider: provider_calls.Provider, *, streamed: bool) -> list[dict[str, Any]]:
    """Return a history whose signed reply answered another first message."""
    reply = _ask(provider, [_say("first")], streamed=streamed)
    return [_say("changed"), {"role": "assistant", "content": reply.raw["content"]}, _say("next")]


@_STREAMED
@pytest.mark.parametrize(
    ("model", "fields"),
    [
        ("claude-sonnet-5-6", {}),
        ("claude-next-9", {}),
        ("us.anthropic.claude-opus-5-5", {}),
        ("claude-sonnet-5-6", {"deployment": "vertex", "auth_style": "bearer"}),
    ],
    ids=["direct", "unknown", "bedrock", "vertex"],
)
def test_a_refused_prefix_is_sent_again_with_the_setting_and_its_beta(
    streamed: bool, model: str, fields: dict[str, Any]
) -> None:
    """The refusal ended the run on every model that agent6 had no row for."""
    with provider_endpoint.messages() as (url, sent):
        provider = _provider(url, model=model, **fields)
        history = _changed(provider, streamed=streamed)
        sent.clear()
        reply = _ask(provider, history, streamed=streamed)
    refused, repeated = sent
    assert (refused.status, repeated.status) == (400, 200)
    assert refused.binding is None and provider_endpoint.BINDING_BETA not in refused.betas
    assert repeated.betas.count(provider_endpoint.BINDING_BETA) == 1
    assert repeated.body == {
        **refused.body,
        "thinking": {**refused.body["thinking"], "block_binding": _DROP},
    }
    assert reply.text == "Done." and reply.thinking_blocks_dropped == 1
    if fields:
        verb = "streamRawPredict" if streamed else "rawPredict"
        assert repeated.path == refused.path == f"/v1/{model}:{verb}"
        assert "model" not in repeated.body and "anthropic_version" in repeated.body
    else:
        assert repeated.path == refused.path == "/v1/messages"
        assert repeated.body["model"] == model


@_STREAMED
def test_the_setting_lasts_for_one_model_in_one_conversation(streamed: bool) -> None:
    """Each later request of the conversation would otherwise be refused once more."""
    conversations = conversation_state.Conversations()

    def ask(provider: anthropic.AnthropicProvider, actor: str) -> list[bool]:
        """Return whether each request of one call carried the setting."""
        sent.clear()
        context = conversations.context(actor, "anthropic", initiator="user")
        _ask(provider, history, streamed=streamed, context=context)
        return [exchange.binding == _DROP for exchange in sent]

    with provider_endpoint.messages() as (url, sent):
        first, second = _provider(url), _provider(url, model="claude-opus-5-5")
        history = _changed(first, streamed=streamed)
        assert ask(first, "worker") == [False, True]
        assert ask(first, "worker") == [True]
        # A provider built anew, as a pick builds one, goes on in the same conversation.
        assert ask(_provider(url), "worker") == [True]
        assert ask(first, "planner") == [False, True]
        assert ask(second, "worker") == [False, True]
        assert ask(first, "worker") == ask(second, "worker") == [True]


@_STREAMED
def test_a_request_without_thinking_gets_adaptive_and_room_for_it(streamed: bool) -> None:
    """A model that thinks unasked signs its blocks too, and `block_binding` needs a type."""
    with provider_endpoint.messages() as (url, sent):
        provider = _provider(url, model="claude-fable-5-2", effort=None)
        history = _changed(provider, streamed=streamed)
        sent.clear()
        _ask(provider, history, streamed=streamed, max_tokens=400)
    refused, repeated = sent
    assert "thinking" not in refused.body and refused.body["max_tokens"] == 400
    assert repeated.body == {
        **refused.body,
        "max_tokens": 24576,
        "thinking": {"type": "adaptive", "block_binding": _DROP},
    }


@_STREAMED
@pytest.mark.parametrize("headers", [{}, {"Anthropic-Beta": provider_endpoint.BINDING_BETA}])
def test_an_operators_own_setting_brings_its_beta(streamed: bool, headers: dict[str, str]) -> None:
    """The API refuses `block_binding` without the beta, which only some models got."""
    with provider_endpoint.messages() as (url, sent):
        provider = _provider(
            url,
            extra_body={"thinking": {"block_binding": _DROP}},
            extra_headers=request_headers.HeaderSet.from_config(headers),
        )
        _ask(provider, _changed(provider, streamed=streamed), streamed=streamed)
    assert [exchange.status for exchange in sent] == [200, 200]
    assert [e.betas.count(provider_endpoint.BINDING_BETA) for e in sent] == [1, 1]


def _configured(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, url: str, **entry: Any
) -> provider_calls.Provider:
    """Return the worker's provider of a session whose entry `mine` dials the endpoint."""
    monkeypatch.setenv("MINE_KEY", _KEY)
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "mine": {
                    "backend": "anthropic",
                    "base_url": url,
                    "api_key_env": "MINE_KEY",
                    **entry,
                }
            },
            "models": {"default": {"model": "mine/claude-sonnet-5-6", "effort": "high"}},
        }
    )
    return role_providers.build_role_provider(
        cfg,
        "worker",
        transcript_sink=provider_types.TranscriptSink(
            tmp_path / "transcripts", objects_dir=tmp_path / "objects"
        ),
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
    )


@_STREAMED
def test_the_journal_names_the_refusal_and_the_transcripts_hold_both_requests(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    """The reason of the first attempt was in no row, since the call itself succeeds."""

    def echo(headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
        if "block_binding" in body["thinking"]:
            return None
        difference = f"The key {headers['x-api-key']} is known. The `tools` list differs."
        return 400, provider_endpoint.bound_elsewhere("messages.1.content.0", difference)

    with provider_endpoint.messages(refuse=echo) as (url, sent):
        provider = _configured(tmp_path, monkeypatch, url)
        _ask(provider, [_say("go")], streamed=streamed)
    row = json.loads((tmp_path / "logs.jsonl").read_text())
    assert row["type"] == "provider.retry"
    reason = sent[0].reply["error"]["message"].replace(_KEY, "<REDACTED>")
    assert reason.endswith("The key <REDACTED> is known. The `tools` list differs.")
    assert row["error"] == (
        'HTTP 400: sending the request again with prefix_mismatch_behavior = "drop_block".'
        f" The API's reason: {reason}"
    )
    transcripts = [
        json.loads(path.read_text()) for path in sorted((tmp_path / "transcripts").iterdir())
    ]
    assert [t["response"]["status"] for t in transcripts] == [400, 200]
    assert [t["request"]["body"]["thinking"] for t in transcripts] == [
        exchange.body["thinking"] for exchange in sent
    ]
    assert _KEY not in json.dumps(transcripts)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (json.dumps(provider_endpoint.invalid_request("x" * 800)), "x" * 800),
        (json.dumps(provider_endpoint.invalid_request("x" * 801)), "x" * 800 + "…"),
        ('{"error": "plain"}', '{"error": "plain"}'),
        ("y" * 801, "y" * 800 + "…"),
    ],
    ids=["whole", "cut", "no message", "no json"],
)
def test_the_reason_of_a_refusal_is_the_apis_message_or_the_body(text: str, reason: str) -> None:
    """A gateway's body can hold the API's words in a shape of its own."""
    assert anthropic._refusal_reason(text) == reason


@_STREAMED
def test_a_renewed_token_leaves_room_for_the_repeated_request(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    """The renewal of the credential used up the call's attempts."""
    minted = tmp_path / "minted"
    script = f"echo x >> '{minted}'; echo token-$(wc -l < '{minted}')"

    def stale(headers: dict[str, str], _body: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
        if len(sent) == 1 and headers["authorization"] == "Bearer token-1":
            return 401, {"error": {"type": "authentication_error", "message": "expired"}}
        return None

    with provider_endpoint.messages(refuse=stale) as (url, sent):
        entry = {"token_command": ["sh", "-c", script], "auth_style": "bearer"}
        provider = _configured(tmp_path, monkeypatch, url, **entry)
        _ask(provider, _changed(provider, streamed=streamed), streamed=streamed)
    assert [exchange.status for exchange in sent[1:]] == [401, 400, 200]
    assert minted.read_text().count("x") == 2


@_STREAMED
def test_the_operators_own_error_setting_is_named_when_it_ends_the_call(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    """The API's text says how to set the behaviour, not that the config had set this one."""
    others = [provider_endpoint.invalid_request("max_tokens: too large")]

    def other(_headers: dict[str, str], _body: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
        return (400, others.pop()) if len(sent) == 2 else None

    strict = {"thinking": {"block_binding": {"prefix_mismatch_behavior": "error"}}}
    with provider_endpoint.messages(refuse=other) as (url, sent):
        provider = _configured(tmp_path, monkeypatch, url, extra_body=strict)
        history = _changed(provider, streamed=streamed)
        with pytest.raises(provider_types.ProviderError) as refused:
            _ask(provider, history, streamed=streamed)
        with pytest.raises(provider_types.ProviderError) as unrelated:
            _ask(provider, history, streamed=streamed)
    assert [exchange.status for exchange in sent] == [200, 400, 400]
    said = str(refused.value)
    assert refused.value.status_code == 400
    assert "The block is bound to a different conversation." in said
    assert said.endswith(
        " providers.mine.extra_body.thinking.block_binding.prefix_mismatch_behavior is"
        ' "error" in your config; without that key the session goes on.'
    )
    assert "max_tokens: too large" in str(unrelated.value)
    assert "in your config" not in str(unrelated.value)


@_STREAMED
def test_disabled_thinking_ends_the_call_with_the_apis_reason(streamed: bool) -> None:
    """Pin the one request: the API takes no `block_binding` beside disabled thinking."""
    with provider_endpoint.messages() as (url, sent):
        history = _changed(_provider(url), streamed=streamed)
        sent.clear()
        with pytest.raises(provider_types.ProviderError, match="bound to a different"):
            _ask(_provider(url, effort="off"), history, streamed=streamed)
    (only,) = sent
    assert only.body["thinking"] == {"type": "disabled"}


@_STREAMED
def test_another_refusal_is_not_sent_again(streamed: bool) -> None:
    """Pin the match: a 400 that names no changed prefix is the caller's to end."""
    refusal = (400, provider_endpoint.invalid_request("Invalid `signature` in `thinking` block"))
    with (
        provider_endpoint.messages(refuse=lambda _headers, _body: refusal) as (url, sent),
        pytest.raises(provider_types.ProviderError, match="Invalid `signature`"),
    ):
        _ask(_provider(url), [_say("go")], streamed=streamed)
    assert len(sent) == 1


# --- whole sessions ----------------------------------------------------------------------------

type _Step = provider_endpoint.Answer | Callable[[], provider_endpoint.Answer]

_READ: provider_endpoint.Answer = ("read_file", {"path": "README.md"})
# The same model under a role whose rules change the prompt.
_CAREFUL = (
    '[models.careful]\nmodel = "anthropic/claude-sonnet-5-6"\neffort = "high"\ndecompose = true\n'
)


@dataclasses.dataclass(frozen=True, slots=True)
class _Sessions:
    """The scripted model of a test's sessions.

    Attributes:
        sent: The requests answered so far.
        steps: What the model does next, one step for each request; a function runs while the
            model's call is open. After the last step the model ends the session.
        models: The rows of the endpoint's model list, none at first.
        write: Writes the global config, with more tables after its own.
    """

    sent: list[provider_endpoint.Exchange]
    steps: list[_Step]
    models: list[dict[str, Any]]
    write: Callable[..., None]

    def run(self, *steps: _Step) -> list[provider_endpoint.Exchange]:
        """Start a run that finishes, and return its requests."""
        return self.drive(steps, "run", "--session-id", "s-AAAAAA", "Inspect it")

    def drive(self, steps: tuple[_Step, ...], *argv: str) -> list[provider_endpoint.Exchange]:
        """Run a command line to its end, and return the requests it sent."""
        self.sent.clear()
        self.steps[:] = steps
        assert roles.cli(*argv) == 0
        assert not self.steps
        return list(self.sent)


@pytest.fixture
def sessions(repo: pathlib.Path) -> Iterator[_Sessions]:  # noqa: F811
    """Serve the sessions of a test, on `claude-sonnet-5-6` and with no gate and no review."""
    steps: list[_Step] = []
    models: list[dict[str, Any]] = []

    def answer(body: dict[str, Any]) -> provider_endpoint.Answer:
        # Only the request for a summary ends on a message that is not a list of blocks.
        if isinstance(body["messages"][-1]["content"], str):
            return "A summary."
        step = steps.pop(0) if steps else launch_env.FINISH
        return step() if callable(step) else step

    with provider_endpoint.messages(answer, models=models) as (url, sent):

        def write(extra: str = "", *, commands: str = "deny") -> None:
            config = paths.global_config_path()
            config.parent.mkdir(parents=True, exist_ok=True)
            config.write_text(
                f'[providers.anthropic]\nbackend = "anthropic"\nbase_url = "{url}"\n'
                'auth_style = "none"\n'
                '[models.default]\nmodel = "anthropic/claude-sonnet-5-6"\neffort = "high"\n'
                f'[sandbox]\nisolation = "none"\nrun_commands = "{commands}"\n'
                f'[git.worktree]\nbase_dir = "{repo.parent / "clones"}"\n'
                '[harness.verify]\ncommand = []\n[review]\nwhen = "never"\n' + extra
            )

        write()
        yield _Sessions(sent, steps, models, write)


def _types(line: str, mode: str = "run") -> Callable[[], provider_endpoint.Answer]:
    """Return the step in which the operator types a line while the model's call is open."""

    def step() -> provider_endpoint.Answer:
        done, said = directive_actions.submit_composer_line(roles.directory(mode=mode), line)
        assert done, said
        return _READ

    return step


def _goes_on(sent: list[provider_endpoint.Exchange]) -> provider_endpoint.Exchange:
    """Check that one request is refused and repeated, and that each later one is taken at once.

    Returns:
        The refused request, which held signed thinking.
    """
    at = [exchange.status for exchange in sent].index(400)
    after = len(sent) - at - 1
    assert after >= 2, "the session ended before a later request"
    assert [exchange.status for exchange in sent] == [200] * at + [400] + [200] * after
    assert [exchange.binding for exchange in sent] == [None] * (at + 1) + [_DROP] * after
    refused, repeated = sent[at : at + 2]
    thinking = {**refused.body["thinking"], "block_binding": _DROP}
    assert repeated.body == {**refused.body, "thinking": thinking}
    assert repeated.reply["input_transformations"]
    return refused


def _compacted(sessions: _Sessions, *later: _Step) -> list[provider_endpoint.Exchange]:
    """Run a session in which the operator types `/compact` during the third call."""
    return sessions.run(_READ, _READ, _types("/compact"), _READ, *later)


def test_a_run_goes_on_after_compact(sessions: _Sessions) -> None:
    """The summary replaced the turns before the kept ones, and the next request ended the run."""
    refused = _goes_on(_compacted(sessions, _READ))
    kept = json.dumps(refused.body["messages"])
    assert "A summary." in kept and "Thought 3." in kept


def _reads(root: pathlib.Path, count: int) -> list[_Step]:
    """Return the steps that read as many files of 15,000 characters each."""
    names = [f"part{n}.txt" for n in range(count)]
    for n, name in enumerate(names):
        (root / name).write_text(f"{n}23456789\n" * 1500, encoding="utf-8")
    return [("read_file", {"path": name}) for name in names]


def test_a_run_goes_on_after_an_automatic_summary(sessions: _Sessions) -> None:
    """The size of the context asks for a summary with no operator at hand."""
    sessions.write(
        "[compaction]\ndrop_at_chars = 69000\nsummarize_at_chars = 70000\n"
        "keep_recent_chars = 40000\n"
    )
    refused = _goes_on(sessions.run(*_reads(pathlib.Path.cwd(), 4), _READ, _READ))
    kept = json.dumps(refused.body["messages"])
    assert "A summary." in kept and '"signature"' in kept


def test_a_run_goes_on_after_old_tool_results_are_dropped(sessions: _Sessions) -> None:
    """A placeholder in the place of an old result changes a message before signed thinking."""
    sessions.write(
        "[compaction]\ndrop_at_chars = 40000\nsummarize_at_chars = 1000000\nelision_gists = false\n"
    )
    sent = sessions.run(*_reads(pathlib.Path.cwd(), 4), _READ, _READ)
    refused = _goes_on(sent)
    assert "A summary." not in json.dumps(refused.body["messages"])
    assert "Thought 1." in json.dumps(refused.body["messages"])


def test_a_run_goes_on_after_a_pick_of_another_role(sessions: _Sessions) -> None:
    """The role's rules change the prompt under a history that stays."""
    sessions.write(_CAREFUL)
    sent = sessions.run(_READ, _types("/model careful"), _READ, _READ)
    refused = _goes_on(sent)
    assert refused is sent[2]
    assert refused.body["system"] != sent[1].body["system"]


def test_a_run_goes_on_after_deny_all(sessions: _Sessions, monkeypatch: pytest.MonkeyPatch) -> None:
    """The denial takes the command tools out of a list that signed thinking was created with."""
    read_answer = ipc_approvals.read_answer

    def answered(session_dir: pathlib.Path, prompt_id: str, **kwargs: Any) -> str | None:
        assert ipc_approvals.write_answer(session_dir, prompt_id, "session-deny")
        return read_answer(session_dir, prompt_id, **kwargs)

    monkeypatch.setattr(ipc_approvals, "read_answer", answered)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "wait")
    sessions.write(commands="ask")
    sent = sessions.run(("run_command", {"argv": ["true"]}), _READ, _READ)
    refused = _goes_on(sent)
    offered, left = ({tool["name"] for tool in e.body["tools"]} for e in (sent[0], refused))
    assert "run_command" in offered - left


def test_a_resume_learns_the_setting_again(sessions: _Sessions) -> None:
    """The setting ends with the execution: a new process is refused once, then goes on."""
    _goes_on(_compacted(sessions, _READ))
    sessions.sent.clear()
    sessions.steps[:] = [_READ, _READ]
    script = "from agent6.ui.cli import entry; raise SystemExit(entry.cli_main())"
    argv = [sys.executable, "-c", script, "resume", "s-AAAAAA", "--steer", "Go on"]
    done = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    assert _goes_on(sessions.sent) is sessions.sent[0]


def test_a_fork_with_another_role_goes_on(sessions: _Sessions) -> None:
    """The fork sends its source's signed thinking under a prompt of its own."""
    sessions.write(_CAREFUL)
    source = sessions.run(_READ, _READ)
    assert {exchange.status for exchange in source} == {200}
    argv = ("fork", "s-AAAAAA", "--model", "careful", "--steer", "Go on")
    assert _goes_on(forked := sessions.drive((_READ, _READ), *argv)) is forked[0]


def _undo(mode: str = "run") -> str:
    """Take back the session's last message, and return the fork that goes on before it."""
    undone = undo.undo_fork((), "s-AAAAAA", cwd=pathlib.Path.cwd())
    assert undone is not None
    fork, text = undone
    assert text == "Look again"
    assert roles.directory(fork, mode).is_dir()
    return fork


def test_an_undo_in_a_compacted_session_goes_on(sessions: _Sessions) -> None:
    """The checkpoint after the summary holds thinking that is bound to the text before it."""
    _goes_on(_compacted(sessions, _READ, _types("Look again"), _READ))
    sent = sessions.drive((_READ, _READ), "resume", _undo(), "--steer", "Look elsewhere")
    assert _goes_on(sent) is sent[0]
    assert "A summary." in json.dumps(sent[0].body["messages"])


def test_an_undo_in_a_run_goes_on(sessions: _Sessions) -> None:
    """The fork's id stands in a description of its tool list, so that list is another one."""
    sessions.run(_READ, _READ, _types("Look again"), _READ)
    sent = sessions.drive((_READ, _READ), "resume", _undo(), "--steer", "Look elsewhere")
    assert _goes_on(sent) is sent[0]
    assert "The `tools` list differs" in sent[0].reply["error"]["message"]


def test_an_undo_alone_changes_nothing_before_the_thinking_it_keeps(sessions: _Sessions) -> None:
    """Pin the cut at the end: a plan's tool list names no session, and nothing is refused."""
    end: provider_endpoint.Answer = (
        "finish_planning",
        {"summary": "Planned.", "plan_markdown": "1. Do it."},
    )
    steer = _types("Look again", "plan")
    argv = ("plan", "--session-id", "s-AAAAAA", "Inspect it")
    sessions.drive((_READ, _READ, steer, _READ, end), *argv)
    argv = ("resume", _undo("plan"), "--steer", "Look elsewhere")
    sent = sessions.drive((_READ, _READ, end), *argv)
    assert [(exchange.status, exchange.binding) for exchange in sent] == [(200, None)] * 3
    assert "Thought 2." in json.dumps(sent[0].body["messages"])


@pytest.mark.parametrize(("listed", "cap"), [(128_000, 128_000), (None, 32_000)])
def test_a_worker_turn_may_use_the_models_maximum_output(
    sessions: _Sessions, listed: int | None, cap: int
) -> None:
    """A turn at a deep effort spent the whole of a smaller cap on thinking and said nothing."""
    sessions.models.append({"id": "claude-sonnet-5-6", "type": "model", "max_tokens": listed})
    sent = _compacted(sessions, _READ)
    caps = {False: set[int](), True: set[int]()}
    for exchange in sent:
        summary = isinstance(exchange.body["messages"][-1]["content"], str)
        caps[summary].add(exchange.body["max_tokens"])
    assert caps == {False: {cap}, True: {24_576}}


def test_a_turn_that_ends_on_the_cap_in_its_thinking_is_named_as_that(
    sessions: _Sessions, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The model omits its thinking, so the reply held no text at all and read as one left empty."""
    monkeypatch.setenv("AGENT6_DEBUG", "1")
    sent = sessions.run(_READ, None, _READ)
    assert {exchange.status for exchange in sent} == {200}
    asked = json.dumps(sent[2].body["messages"])
    assert "Your previous turn spent its whole output budget (32000 tokens) on reasoning" in asked
    said = capsys.readouterr()
    assert (
        "LOOP: reasoning_starvation at turn 2: the reply ended on the output cap after 32000 output"
        " tokens, with no text and no tool call. providers.anthropic.extra_body.max_tokens sets the"
        " cap.\n"
    ) in said.out + said.err
