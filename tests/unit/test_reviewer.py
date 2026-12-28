# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the reviewer call + run_panel (with fake providers, no network)."""

from __future__ import annotations

import itertools
import json
import time
from typing import Any, Literal, cast
from unittest import mock

import pytest

from agent6 import kinds, llm_json
from agent6.harness.review import gate as review_gate
from agent6.harness.review import panel as review_panel
from agent6.harness.review import verdict as review_verdict
from agent6.prompts import review
from agent6.providers import provider_calls, provider_types
from agent6.sessions import completion, journal_tools
from agent6.tools import results
from tests import review_env

SAMPLE_DIFF = """\
--- a/foo.py
+++ b/foo.py
@@ -10,2 +10,3 @@ def f():
     x = 1
+    token = "sk-secret"
     return x
"""

_BLOCK_JSON = (
    '{"summary":"leak","findings":[{'
    '"severity":"block","location":{"path":"foo.py","side":"head","start_line":11,"end_line":11},'
    '"title":"secret leak","detail":"hardcoded"}]}'
)


class _Resp:
    def __init__(
        self,
        text: str,
        *,
        stop_reason: str = "end_turn",
        output_tokens: int = 10,
        thinking: str = "",
    ) -> None:
        self.text = text
        self.stop_reason = stop_reason
        self.output_tokens = output_tokens
        # As the providers build it: reasoning rides as a thinking block in raw.
        self.raw: dict[str, Any] = (
            {"content": [{"type": "thinking", "thinking": thinking}]} if thinking else {}
        )


class _FakeProvider:
    def __init__(self, text: str) -> None:
        self._text = text
        self.calls = 0

    def call(self, **kw: Any) -> Any:
        self.calls += 1
        return _Resp(self._text)


class _ErrProvider:
    def call(self, **kw: Any) -> Any:
        raise provider_types.ProviderError("boom")


def _prov(text: str) -> provider_calls.Provider:
    return cast(provider_calls.Provider, _FakeProvider(text))


def _ctx() -> review_panel.ReviewContext:
    return review_panel.ReviewContext(task="add auth", diff=SAMPLE_DIFF, verification="passed")


def test_structured_review_parses_clean_json() -> None:
    v = review_env.single_verdict(
        _prov(_BLOCK_JSON), _ctx(), reviewer_index=0, focus="security", model_route="m1"
    )
    assert v.error is None and v.verdict == "block"
    assert str(v.findings[0].location) == "foo.py:11"


def test_structured_review_parses_fenced_json_with_prose() -> None:
    text = f"Here is my review:\n```json\n{_BLOCK_JSON}\n```\nDone."
    v = review_env.single_verdict(
        _prov(text), _ctx(), reviewer_index=0, focus="s", model_route="m1"
    )
    assert v.error is None and v.verdict == "block" and len(v.findings) == 1


def test_an_extra_verdict_field_has_no_vote() -> None:
    reply = json.loads(_BLOCK_JSON)
    reply["verdict"] = "pass"
    report = review_verdict.verdict_from_obj(reply, 0, "s", "m")
    assert report.verdict == "block" and report.error is None
    report = review_verdict.verdict_from_obj({"verdict": "block", "findings": []}, 0, "s", "m")
    assert report.verdict == "pass" and report.error is None


def test_a_two_word_category_cannot_discard_a_valid_block() -> None:
    reply = json.loads(_BLOCK_JSON)
    reply["findings"][0]["category"] = "access control"
    report = review_verdict.verdict_from_obj(reply, 0, "s", "m")
    assert report.error is None and report.verdict == "block"
    (finding,) = report.findings
    assert finding.title == "secret leak" and "category" not in finding.model_dump()


def test_a_non_object_finding_is_not_an_empty_review() -> None:
    report = review_verdict.verdict_from_obj({"findings": [None]}, 0, "s", "m")
    assert report.error and report.verdict == "abstain"


def test_structured_review_junk_output_abstains() -> None:
    v = review_env.single_verdict(
        _prov("I could not produce JSON, sorry."),
        _ctx(),
        reviewer_index=0,
        focus="s",
        model_route="m1",
    )
    assert v.error is not None and v.verdict == "abstain"  # abstain, never a false pass-as-real


@pytest.mark.parametrize("text", ["{}", '{"findings": "invalid"}', '{"verdict": "pass"}'])
def test_structured_review_without_a_findings_array_abstains(text: str) -> None:
    v = review_env.single_verdict(
        _prov(text), _ctx(), reviewer_index=0, focus="s", model_route="m1"
    )
    assert v.error == "invalid reviewer findings: expected an array"


def test_structured_review_provider_error_abstains() -> None:
    v = review_env.single_verdict(
        cast(provider_calls.Provider, _ErrProvider()),
        _ctx(),
        reviewer_index=0,
        focus="s",
        model_route="m1",
    )
    assert v.error is not None and "provider" in v.error


def test_structured_review_starved_output_names_the_cap() -> None:
    """A reasoning model can spend the whole output cap before emitting any content (kimi-k3.

    Finish_reason=length, 0 content chars, ~5.8k reasoning chars, every reviewer abstained).
    "unparseable reviewer output" blamed the parser for the provider's truncation and hid the one
    actionable fact.
    """
    starved = _FakeProvider("")
    starved_resp = _Resp("", stop_reason="length", output_tokens=4500)
    starved.call = lambda **_kw: starved_resp  # pyrefly: ignore[method-assign]
    v = review_env.single_verdict(
        cast(provider_calls.Provider, starved),
        _ctx(),
        reviewer_index=0,
        focus="s",
        model_route="kimi-k3",
    )
    assert v.error is not None and v.verdict == "abstain"
    assert "unparseable" not in v.error
    assert "hit the cap" in v.error and "stop_reason=length" in v.error
    assert "4500" in v.error

    # Truncated mid-answer (partial JSON) names the truncation, not the parser.
    cut = _FakeProvider("")
    cut_resp = _Resp('{"verdict": "blo', stop_reason="length", output_tokens=1500)
    cut.call = lambda **_kw: cut_resp  # pyrefly: ignore[method-assign]
    v2 = review_env.single_verdict(
        cast(provider_calls.Provider, cut), _ctx(), reviewer_index=0, focus="s", model_route="m1"
    )
    assert v2.error is not None
    assert "mid-answer" in v2.error


_CUT_ERRORS = {
    "length": (
        "output hit the cap {where} (stop_reason=length, 1500 output tokens);"
        " raise max_tokens or use a model with more output headroom"
    ),
    "model_context_window_exceeded": (
        "output hit the end of the context window {where}"
        " (stop_reason=model_context_window_exceeded, 1500 output tokens);"
        " use a model with a larger context window"
    ),
}


@pytest.mark.parametrize("stop", _CUT_ERRORS)
@pytest.mark.parametrize(
    ("text", "where"),
    [
        ('{"findings": [], "summary": "ok"}', "mid-answer"),
        ("", "before emitting any content (likely all reasoning)"),
    ],
    ids=["parses", "empty"],
)
def test_a_cut_reply_gives_no_verdict_even_where_its_json_parses(
    text: str, where: str, stop: str
) -> None:
    """JSON that closes before the cut read as the verdict: findings after it were lost."""
    cut = _FakeProvider("")
    reply = _Resp(text, stop_reason=stop, output_tokens=1500)
    cut.call = lambda **_kw: reply  # pyrefly: ignore[method-assign]
    v = review_env.single_verdict(
        cast(provider_calls.Provider, cut), _ctx(), reviewer_index=0, focus="s", model_route="m1"
    )
    assert (v.verdict, v.error) == ("abstain", _CUT_ERRORS[stop].format(where=where))


@pytest.mark.parametrize(
    ("stop_reason", "asked_for_tools", "error"),
    [
        ("answered", False, _CUT_ERRORS["length"].format(where="mid-answer")),
        ("reply_cut", False, _CUT_ERRORS["length"].format(where="mid-answer")),
        ("answered", True, "the limit"),
        ("max_turns", True, "the limit"),
        ("provider_error", False, '{"findings": []}'),
    ],
)
def test_a_record_of_a_cut_reply_names_the_cut(
    stop_reason: str, asked_for_tools: bool, error: str
) -> None:
    """An older record calls the same reply `answered`."""
    record = completion.CompletionRecord(
        text='{"findings": []}',
        stop_reason=stop_reason,
        output_tokens=1500,
        calls=1,
        response_stop_reason="length",
        response_output_tokens=1500,
        asked_for_tools=asked_for_tools,
    )
    assert review_verdict.completion_error(record, limit_error="the limit") == error


def test_an_empty_reviewer_response_says_it_returned_nothing() -> None:
    """An empty reviewer response says it returned nothing.

    Observed live: the upstream answered finish_reason=error with a null body after the model spent
    16,801 tokens in the reasoning channel. There was nothing to parse, and "unparseable reviewer
    output" blames the parser for it.
    """
    empty = _FakeProvider("")
    empty_resp = _Resp("", stop_reason="error", output_tokens=16801)
    empty.call = lambda **_kw: empty_resp  # pyrefly: ignore[method-assign]

    v = review_env.single_verdict(
        cast(provider_calls.Provider, empty),
        _ctx(),
        reviewer_index=0,
        focus="s",
        model_route="kimi-k2.6",
    )

    assert v.error is not None and v.verdict == "abstain"
    assert "unparseable" not in v.error
    assert "returned no content" in v.error
    assert "stop_reason=error" in v.error and "16801" in v.error

    # The sibling shape, observed on the same model: a clean stop, no content,
    # and the whole answer spent in the reasoning channel. Reported as bare
    # "no content" it read like the upstream error above, and the operator had
    # no way to tell a broken call from a model that only ever thinks.
    thinker = _FakeProvider("")
    thought = _Resp("", stop_reason="stop", output_tokens=7160, thinking="t" * 30_175)
    thinker.call = lambda **_kw: thought  # pyrefly: ignore[method-assign]

    v2 = review_env.single_verdict(
        cast(provider_calls.Provider, thinker),
        _ctx(),
        reviewer_index=0,
        focus="s",
        model_route="kimi-k2.6",
    )

    assert v2.error is not None
    assert "30,175 chars of it in the reasoning channel" in v2.error


def test_coerce_findings_normalizes_only_unknown_severity() -> None:
    raw = [
        {
            "severity": "critical",
            "location": {"path": "a", "side": "head", "start_line": 1, "end_line": 1},
            "title": "t",
        },
        {
            "severity": "block",
            "location": {"path": "b", "side": "head", "start_line": 2, "end_line": 2},
            "title": "ok",
        },
    ]
    fs = review_verdict.coerce_findings(raw)
    assert len(fs) == 2
    assert fs[0].severity == "warn"
    assert fs[1].severity == "block"


@pytest.mark.parametrize(
    "location",
    [
        None,
        {"path": "../secret", "side": "head"},
        {"path": "foo.py", "side": "head", "start_line": 11},
        {"path": "foo.py", "side": "head", "start_line": 11, "end_line": 0},
    ],
)
def test_invalid_locations_abstain_instead_of_passing(location: object) -> None:
    payload = json.loads(_BLOCK_JSON)
    payload["findings"][0]["location"] = location
    verdict = review_env.single_verdict(
        _prov(json.dumps(payload)), _ctx(), reviewer_index=3, focus="security", model_route="m1"
    )
    assert verdict.verdict == "abstain" and not verdict.findings
    assert verdict.error is not None and "invalid reviewer findings" in verdict.error
    assert verdict.reviewer_index == 3
    assert "input_value=" not in verdict.error
    if location == {"path": "foo.py", "side": "head", "start_line": 11}:
        assert verdict.error == (
            "invalid reviewer findings: location: review lines must both be set or both be unset"
        )


def test_provider_findings_keep_the_title_and_detail_caps() -> None:
    payload = json.loads(_BLOCK_JSON)
    payload["findings"][0].update(title="t" * 201, detail="d" * 1001, suggestion="s" * 2001)
    verdict = review_env.single_verdict(
        _prov(json.dumps(payload)), _ctx(), reviewer_index=0, focus="security", model_route="m1"
    )
    assert verdict.error is None
    assert verdict.findings[0].title == "t" * 200
    assert verdict.findings[0].detail == "d" * 1000
    assert verdict.findings[0].suggestion == "s" * 2000


def test_finding_text_is_one_line() -> None:
    (finding,) = review_verdict.coerce_findings(
        [
            {
                "severity": "warn",
                "location": {"path": "foo.py", "side": "head", "start_line": 11, "end_line": 11},
                "title": "first\n- [block] invented",
                "detail": "one\ntwo",
            }
        ]
    )
    assert str(finding.location) == "foo.py:11"
    assert finding.title == "first - [block] invented"
    assert finding.detail == "one two"


def test_run_panel_distinct_models_quorum_blocks() -> None:
    reviewers = [
        review_env.reviewer(focus="security", model="m1", provider=_prov(_BLOCK_JSON)),
        review_env.reviewer(focus="correctness", model="m2", provider=_prov(_BLOCK_JSON)),
    ]
    res = review_env.run_panel(
        reviewers,
        _ctx(),
        block_on="model_quorum",
        min_blocking_models=2,
        panel_id="p",
        max_turns=20,
    )
    assert res.blocked is True and res.blocking_model_count == 2
    assert [v.reviewer_index for v in res.per_reviewer] == [0, 1]
    assert [v.model_route for v in res.per_reviewer] == ["m1", "m2"]


def test_run_panel_advisory_never_blocks() -> None:
    reviewers = [review_env.reviewer(focus="security", model="m1", provider=_prov(_BLOCK_JSON))]
    res = review_env.run_panel(
        reviewers, _ctx(), block_on="none", min_blocking_models=2, panel_id="p", max_turns=20
    )
    assert res.blocked is False
    assert (
        res.merged_findings and res.merged_findings[0].severity == "block"
    )  # reported, not gating


def test_run_panel_concurrent_preserves_order_and_aggregates() -> None:
    # 3 reviewers, distinct models, concurrency=3: results stay in reviewer order and the
    # grounded min_blocking_models still blocks (thread pool must not change the verdict).
    reviewers = [
        review_env.reviewer(focus="security", model="m1", provider=_prov(_BLOCK_JSON)),
        review_env.reviewer(focus="correctness", model="m2", provider=_prov(_BLOCK_JSON)),
        review_env.reviewer(focus="edge", model="m3", provider=_prov(_BLOCK_JSON)),
    ]
    res = review_env.run_panel(
        reviewers,
        _ctx(),
        block_on="model_quorum",
        min_blocking_models=2,
        panel_id="p",
        max_turns=20,
        concurrency=3,
    )
    assert [v.reviewer_index for v in res.per_reviewer] == [0, 1, 2]
    assert [v.focus for v in res.per_reviewer] == ["security", "correctness", "edge"]
    assert res.blocked is True and res.blocking_model_count == 3


# A routed reviewer leaves pinned reviewers on their configured models.


def _cfg_with_reviewers(reviewers: tuple[dict[str, str], ...]) -> Any:
    from agent6.config import model as config_model

    return config_model.Config.model_validate(
        {
            "providers": {"anthropic": {"backend": "anthropic", "api_key_env": "FAKE_KEY"}},
            "models": {
                "default": {"model": "anthropic/default-model"},
                "reviewer": {"model": "anthropic/reviewer-default"},
            },
            "review": {"when": "finish", "reviewers": list(reviewers)},
        }
    )


def _stub_reviewer_provider(*_a: Any, **_k: Any) -> provider_calls.Provider:
    """Stand in for `_provider_from_entry` and `_build_role_provider` so a reviewer needs no key.

    The test asserts on the reviewer label.
    """
    return _prov("{}")


def test_a_routed_reviewer_leaves_pinned_reviewers_alone(monkeypatch: Any) -> None:
    """A routed reviewer leaves pinned reviewers alone.

    A reviewer pinned to a provider and model in `[review].reviewers` keeps that route.
    """
    from agent6.app import role_providers

    monkeypatch.setattr(role_providers, "_provider_from_entry", _stub_reviewer_provider)
    cfg = _cfg_with_reviewers(
        (
            {"focus": "security", "model": "anthropic/claude-opus-4-8"},
            {"focus": "correctness", "model": "anthropic/some-model"},
        )
    )
    cfg = cfg.with_model_route("reviewer", cfg.model_route("anthropic/claude-haiku-override"))

    reviewers = role_providers.resolve_reviewers(cfg)
    assert [s.model for s in reviewers] == [
        "anthropic/claude-opus-4-8",
        "anthropic/some-model",
    ]
    assert [s.focus for s in reviewers] == ["security", "correctness"]


def test_build_reviewers_no_override_keeps_pinned_models(monkeypatch: Any) -> None:
    from agent6.app import role_providers

    monkeypatch.setattr(role_providers, "_provider_from_entry", _stub_reviewer_provider)
    cfg = _cfg_with_reviewers(({"focus": "security", "model": "anthropic/claude-opus-4-8"},))

    reviewers = role_providers.resolve_reviewers(cfg)
    assert reviewers[0].model == "anthropic/claude-opus-4-8"  # unchanged when no --model


def test_a_bare_focus_reviewer_follows_the_routed_reviewer(monkeypatch: Any) -> None:
    """A bare-focus reviewer inherits the reviewer role's route."""
    from agent6.app import role_providers

    monkeypatch.setattr(role_providers, "_provider_from_entry", _stub_reviewer_provider)
    cfg = _cfg_with_reviewers(({"focus": "correctness"},))
    cfg = cfg.with_model_route("reviewer", cfg.model_route("anthropic/claude-haiku-override"))

    reviewers = role_providers.resolve_reviewers(cfg)
    assert reviewers[0].model == "anthropic/claude-haiku-override"


def test_bare_and_pinned_routes_to_the_same_model_count_once(monkeypatch: Any) -> None:
    from agent6.app import role_providers

    def blocking_provider(*_a: Any, **_k: Any) -> provider_calls.Provider:
        return _prov(_BLOCK_JSON)

    monkeypatch.setattr(role_providers, "_provider_from_entry", blocking_provider)
    cfg = _cfg_with_reviewers(
        (
            {"focus": "correctness"},
            {"focus": "security", "model": "anthropic/reviewer-default"},
        )
    )
    reviewers = role_providers.resolve_reviewers(cfg)
    assert [reviewer.model for reviewer in reviewers] == [
        "anthropic/reviewer-default",
        "anthropic/reviewer-default",
    ]
    reviewers = [review_env.reviewer(s.focus, s.model, _prov(_BLOCK_JSON)) for s in reviewers]
    result = review_env.run_panel(
        reviewers,
        _ctx(),
        block_on="model_quorum",
        min_blocking_models=2,
        panel_id="p",
        max_turns=20,
    )
    assert result.blocking_model_count == 1 and result.blocked is False


# --- the reviewer's tool loop --------------------------------------------------


class _ReviewerResp:
    def __init__(
        self, text: str = "", tool_uses: tuple[Any, ...] = (), raw: dict[str, Any] | None = None
    ) -> None:
        self.text = text
        self.tool_uses = list(tool_uses)
        self.raw = raw or {"content": []}


class _ReviewerProvider:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def call(self, **kw: Any) -> Any:
        self.calls += 1
        return self._responses.pop(0)


@pytest.mark.parametrize("max_turns", [1, 2, 20])
def test_reviewer_first_request_names_the_call_budget(max_turns: int) -> None:
    """The panel reviewer sees its reply budget without a request for a separate vote."""
    provider = mock.MagicMock()
    provider.call.return_value = _ReviewerResp(text=_BLOCK_JSON)
    verdict = review_env.single_verdict(
        provider,
        _ctx(),
        reviewer_index=0,
        focus="security",
        model_route="m1",
        dispatch=mock.MagicMock(),
        max_turns=max_turns,
    )
    assert verdict.error is None
    system = provider.call.call_args_list[0].kwargs["system"]
    assert system.startswith(
        "Review the change in the first message against its task. Focus: security."
    )
    assert f"You have {max_turns} replies, tool calls included." in system
    assert "A tool call in the last reply is not run." in system
    assert "verdict" not in system
    assert '"category"' not in system
    if max_turns == 1:
        messages = json.dumps(provider.call.call_args_list[0].kwargs["messages"])
        assert (
            '<harness topic=\\"reply\\">reply 1 of 1, the last. A tool call here is not run.'
            in messages
        )


def test_the_review_prompt_says_what_the_first_message_holds() -> None:
    """It promised the whole task, every earlier finding and a verify result of the diff."""
    system = " ".join(review.panel_prompt("security", max_turns=7).split())
    assert (
        "The first message holds the task (its first 4,000 characters), the project's rules"
        " (AGENTS.md from the base tree, or a note that there are none), the last verify result"
        " (it can predate the last edits), the diff, and up to 20 findings already reported."
    ) in system
    assert (
        "- A finding is kept when its location is in the diff: a path the diff touches on the"
        " given `side`, with lines that overlap a hunk on that side, or no lines for the whole"
        " file."
    ) in system
    location = {"path": "foo.py", "side": "head", "start_line": 11, "end_line": 11}
    raised = review_verdict.coerce_findings(
        [{"severity": "warn", "location": location, "title": f"finding {n}"} for n in range(21)]
    )
    ctx = review_panel.ReviewContext(task="t" * 4000 + "CUT", diff="+x", prior_findings=raised)
    task, _rules, verify, already, diff = review_verdict.build_user_message(ctx).split("\n\n")
    assert task == "TASK:\n" + "t" * 4000
    assert verify == "VERIFY: not run."
    assert already.count("; ") == 19 and already.endswith("foo.py:11 finding 19")
    assert diff == "DIFF:\n+x"


def test_reviewer_returns_a_verdict_on_the_sixth_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Five tool rounds leave the sixth call for a verdict, however long they took."""
    clock = itertools.count(0, 100.0)
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    tu = {"name": "read_file", "id": "t1", "input": {"path": "caller.py"}}
    provider = _ReviewerProvider(
        [
            _ReviewerResp(tool_uses=(tu,), raw={"content": [{"type": "tool_use", **tu}]})
            for _ in range(5)
        ]
        + [_ReviewerResp(text=_BLOCK_JSON)]
    )
    dispatched: list[str] = []

    def dispatch(name: str, inp: dict[str, Any], *, origin: object = None) -> results.ToolResult:
        dispatched.append(name)
        return results.RawResult({"content": "read_doc(x)"})

    v = review_env.single_verdict(
        cast(provider_calls.Provider, provider),
        _ctx(),
        reviewer_index=0,
        focus="security",
        model_route="m1",
        dispatch=dispatch,
        max_turns=6,
    )
    assert v.error is None and v.verdict == "block" and v.findings[0].title == "secret leak"
    assert provider.calls == 6
    assert dispatched == ["read_file"] * 5


def test_reviewer_abstains_after_six_calls_without_a_verdict() -> None:
    """A reviewer that keeps requesting tools abstains after six provider calls."""
    tu = {"name": "read_file", "id": "t1", "input": {"path": "."}}
    provider = _ReviewerProvider(
        [
            _ReviewerResp(tool_uses=(tu,), raw={"content": [{"type": "tool_use", **tu}]})
            for _ in range(10)
        ]
    )
    v = review_env.single_verdict(
        cast(provider_calls.Provider, provider),
        _ctx(),
        reviewer_index=0,
        focus="s",
        model_route="m1",
        dispatch=lambda n, i, origin=None: results.RawResult({"entries": []}),
        max_turns=6,
    )
    assert v.error == "no verdict within 6 turns"
    assert provider.calls == 6


def test_reviewer_skips_dispatch_on_final_turn() -> None:
    # The last allowed model call returns tool_uses and no verdict: the reviewer is
    # about to abstain, and no model call follows to consume the results, so the
    # final round's tools must not be executed (pure waste).
    tu = {"name": "read_file", "id": "t1", "input": {"path": "x.py"}}
    provider = _ReviewerProvider(
        [
            _ReviewerResp(tool_uses=(tu,), raw={"content": [{"type": "tool_use", **tu}]})
            for _ in range(3)
        ]
    )
    dispatched: list[str] = []

    def dispatch(name: str, inp: dict[str, Any], *, origin: object = None) -> results.ToolResult:
        dispatched.append(name)
        return results.RawResult({"ok": True})

    v = review_env.single_verdict(
        cast(provider_calls.Provider, provider),
        _ctx(),
        reviewer_index=0,
        focus="s",
        model_route="m1",
        dispatch=dispatch,
        max_turns=3,
    )
    assert v.error == "no verdict within 3 turns"
    assert provider.calls == 3  # every model call still happens
    assert dispatched == ["read_file", "read_file"]  # rounds 1-2; final skipped


def test_run_panel_runs_a_reviewer_through_its_tool_loop() -> None:
    tu = {"name": "read_file", "id": "t1", "input": {"path": "x.py"}}
    prov = _ReviewerProvider(
        [
            _ReviewerResp(tool_uses=(tu,), raw={"content": [{"type": "tool_use", **tu}]}),
            _ReviewerResp(text=_BLOCK_JSON),
        ]
    )
    reviewer = review_env.reviewer(
        focus="security", model="m1", provider=cast(provider_calls.Provider, prov)
    )
    res = review_env.run_panel(
        [reviewer],
        _ctx(),
        block_on="any",
        min_blocking_models=2,
        panel_id="p",
        max_turns=2,
        dispatch=lambda n, i, origin=None: results.RawResult({"ok": True}),
    )
    assert prov.calls == 2 and res.blocked is True  # the reviewer ran the tool loop and blocked


def test_extract_json_prefers_the_verdict_object_over_a_stray_preamble() -> None:
    # A reasoning model may emit a throwaway object before the real verdict, or
    # wrap it in a fence with prose. Prefer the LAST object carrying verdict/findings.
    text = (
        'I will think first {"note": "scratch"} and here is my answer:\n'
        '```json\n{"verdict": "pass", "summary": "ok", "findings": []}\n```\n'
    )
    obj = llm_json.extract_json(text, prefer=("verdict", "findings"))
    assert obj is not None and obj["verdict"] == "pass" and obj["summary"] == "ok"


@pytest.mark.parametrize(
    "prose", ['The 12" screen note aside, verdict:', "The template opens a { it never closes."]
)
def test_extract_json_finds_the_verdict_past_a_stray_quote_or_brace(prose: str) -> None:
    """One unpaired quote or brace in the prose before a verdict hid it from the brace scanner."""
    obj = llm_json.extract_json(f'{prose} {{"verdict": "pass"}}', prefer=("verdict", "findings"))
    assert obj == {"verdict": "pass"}


def test_a_verdict_cut_off_after_a_finding_names_the_truncation() -> None:
    """A cut-off verdict's complete findings are not read as the reply.

    Read as one, a finding failed as an invalid verdict and hid the output cap.
    """
    cut = _FakeProvider("")
    cut_resp = _Resp(_BLOCK_JSON[:-2] + ',{"categ', stop_reason="length", output_tokens=1500)
    cut.call = lambda **_kw: cut_resp  # pyrefly: ignore[method-assign]
    v = review_env.single_verdict(
        cast(provider_calls.Provider, cut), _ctx(), reviewer_index=0, focus="s", model_route="m1"
    )
    assert v.verdict == "abstain"
    assert v.error is not None and "mid-answer" in v.error


def test_extract_json_ignores_braces_inside_strings() -> None:
    obj = llm_json.extract_json(
        '{"verdict": "block", "summary": "a } brace { in text", "findings": []}',
        prefer=("verdict", "findings"),
    )
    assert obj is not None and obj["verdict"] == "block"


def test_a_verdict_alongside_a_tool_call_on_the_last_turn_abstains() -> None:
    """Even valid findings beside an unexecuted tool call cannot block a run."""
    tu = {"name": "read_file", "id": "t1", "input": {"path": "x.py"}}
    provider = _ReviewerProvider(
        [_ReviewerResp(text=_BLOCK_JSON, tool_uses=(tu,), raw={"content": []})]
    )
    v = review_env.single_verdict(
        cast(provider_calls.Provider, provider),
        _ctx(),
        reviewer_index=0,
        focus="s",
        model_route="m1",
        dispatch=lambda n, i, origin=None: results.RawResult({"ok": True}),
        max_turns=1,
    )
    assert v.verdict == "abstain" and v.findings == ()
    assert v.error == "no verdict within 1 turn"


def test_run_panel_executor_crash_retains_diagnostics() -> None:
    """An executor failure retains every reviewer as an abstention with its diagnostic."""

    class _BoomProvider:
        def call(self, **kw: Any) -> Any:
            raise RuntimeError("unexpected reviewer crash")

    reviewers = [
        review_env.reviewer(focus="a", model="m", provider=_prov(_BLOCK_JSON)),
        review_env.reviewer(
            focus="b", model="m", provider=cast(provider_calls.Provider, _BoomProvider())
        ),
    ]
    result = review_env.run_panel(
        reviewers,
        _ctx(),
        block_on="none",
        min_blocking_models=2,
        panel_id="p",
        max_turns=20,
        concurrency=2,
    )
    assert result.abstaining_reviewer_count == 2
    assert all("unexpected reviewer crash" in (v.error or "") for v in result.per_reviewer)


def test_run_panel_concurrency_limit_is_honored() -> None:
    """min(concurrency, len(reviewers)) reviewers run at once; the rest queue."""
    import threading
    import time

    lock = threading.Lock()
    active = 0
    peak = 0

    class _SlowProvider:
        def call(self, **kw: Any) -> Any:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return _Resp(_BLOCK_JSON)

    reviewers = [
        review_env.reviewer(
            focus=f"s{i}", model="m", provider=cast(provider_calls.Provider, _SlowProvider())
        )
        for i in range(6)
    ]
    res = review_env.run_panel(
        reviewers,
        _ctx(),
        block_on="none",
        min_blocking_models=2,
        panel_id="p",
        max_turns=20,
        concurrency=2,
    )
    assert len(res.per_reviewer) == 6
    assert peak <= 2


def test_empty_roster_builds_one_security_reviewer_on_the_reviewer_route(monkeypatch: Any) -> None:
    """An empty roster still builds the in-loop panel's default reviewer."""
    from agent6.app import role_providers

    monkeypatch.setattr(role_providers, "_provider_from_entry", _stub_reviewer_provider)
    reviewers = role_providers.resolve_reviewers(_cfg_with_reviewers(()))
    assert [(s.focus, s.model) for s in reviewers] == [
        ("security", "anthropic/reviewer-default"),
    ]


@pytest.mark.parametrize(
    "extra", ["  " + "x" * 1100, None, ["a"]], ids=["long-text", "null", "list"]
)
def test_an_unknown_reply_key_cannot_discard_a_valid_block(extra: object) -> None:
    """A key the reply format does not name never removes a valid verdict and its findings."""
    reply = json.loads(_BLOCK_JSON)
    reply["risk"] = extra
    verdict = review_verdict.verdict_from_obj(reply, 0, "security", "provider/model")
    assert verdict.verdict == "block" and len(verdict.findings) == 1


def test_reviewer_preserves_image_result() -> None:
    """A reviewer retains image blocks instead of flattening or clipping them."""
    tu = {"name": "read_file", "id": "t1", "input": {"path": "page.png"}}
    provider = mock.MagicMock()
    provider.call.side_effect = [
        _ReviewerResp(tool_uses=(tu,), raw={"content": [{"type": "tool_use", **tu}]}),
        _ReviewerResp(text=_BLOCK_JSON),
    ]
    image = kinds.MediaAttachment(b"x" * 90000, "image/png", "page.png")
    verdict = review_env.single_verdict(
        provider,
        _ctx(),
        reviewer_index=0,
        focus="ui",
        model_route="p/m",
        dispatch=lambda name, inp, origin=None: results.ReadMediaResult(image),
        max_turns=2,
    )
    assert verdict.error is None
    # The opening, the reply count, the call, then its result.
    reply = provider.call.call_args_list[1].kwargs["messages"][3]["content"][0]
    assert reply["tool_use_id"] == "t1"
    assert reply["content"][1]["source"]["data"] == "eHh4" * 30000


@pytest.mark.parametrize(
    ("modality", "media_type", "path"),
    [("document", "application/pdf", "page.pdf"), ("image", "image/png", "page.png")],
)
@pytest.mark.parametrize(
    ("reason", "detail"),
    [
        ("invalid", "the provider rejected the {modality} as malformed"),
        ("too_large", "the {modality} exceeds the provider's size limit"),
        ("unsupported", "{modality} input is unsupported"),
    ],
)
def test_reviewer_uses_shared_media_recovery_without_rerunning_tools(
    modality: Literal["image", "document"],
    media_type: str,
    path: str,
    reason: Literal["unsupported", "invalid", "too_large"],
    detail: str,
) -> None:
    """The retry replaces the attachment with the refusal without repeating read_file."""
    from agent6 import media
    from agent6.harness import provider_call

    tu = {"name": "read_file", "id": "t1", "input": {"path": path}}
    provider = mock.MagicMock()
    provider.call.side_effect = [
        _ReviewerResp(tool_uses=(tu,), raw={"content": [{"type": "tool_use", **tu}]}),
        provider_types.MediaInputError(modality=modality, reason=reason),
        _ReviewerResp(text=_BLOCK_JSON),
    ]
    attachment = kinds.MediaAttachment(b"x", media_type, path)
    dispatch = mock.Mock(return_value=results.ReadMediaResult(attachment))
    recovery = provider_call.MediaRecovery(media.InputCapabilities(kinds.ModelRoute("p", "m")))
    emit = mock.Mock()
    verdict = review_env.single_verdict(
        provider,
        _ctx(),
        reviewer_index=0,
        focus="ui",
        model_route="p/m",
        dispatch=dispatch,
        max_turns=3,
        recovery=recovery,
        emit=emit,
    )
    assert verdict.error is None
    assert provider.call.call_count == 3 and dispatch.call_count == 1
    # The last message is the reply count; the result is the one before it.
    sent = provider.call.call_args_list[1].kwargs["messages"][-2]["content"][0]
    assert sent["tool_use_id"] == "t1"
    assert sent["content"][1]["type"] == modality
    retry = provider.call.call_args.kwargs["messages"][-2]["content"][0]
    text = f"Cannot deliver {modality} {path!r} to p/m: {detail.format(modality=modality)}."
    assert retry == {**sent, "content": text}
    assert recovery.unsupported == ({modality} if reason == "unsupported" else set())
    emit.assert_called_once()
    refused = emit.call_args.args[0]
    assert refused.provider_tool_call_id == "t1" and refused.reason == reason


def test_panel_media_refusals_follow_the_reviewer_not_the_shared_dispatch() -> None:
    """A text-only reviewer refuses locally while a vision one receives the same tool result."""
    from agent6 import kinds, media
    from agent6.tools import results

    tu = {"name": "read_file", "id": "t1", "input": {"path": "page.png"}}
    reviewers: list[review_gate.Reviewer] = []
    role_providers: list[Any] = []
    cases: tuple[tuple[str, media.Support], ...] = (
        ("text", "unsupported"),
        ("vision", "supported"),
    )
    for model, support in cases:
        provider = mock.MagicMock()
        provider.call.side_effect = [
            _ReviewerResp(tool_uses=(tu,), raw={"content": [{"type": "tool_use", **tu}]}),
            _ReviewerResp(text=_BLOCK_JSON),
        ]
        role_providers.append(provider)
        reviewers.append(
            review_env.reviewer(
                focus="ui",
                model=f"p/{model}",
                provider=provider,
                media_input=media.InputCapabilities(kinds.ModelRoute("p", model), image=support),
            )
        )
    dispatch = mock.Mock(
        return_value=results.ReadMediaResult(kinds.MediaAttachment(b"x", "image/png", "page.png"))
    )
    review_env.run_panel(
        reviewers,
        _ctx(),
        block_on="none",
        min_blocking_models=1,
        panel_id="p",
        max_turns=2,
        dispatch=dispatch,
    )
    replies = [
        p.call.call_args.kwargs["messages"][-2]["content"][0]["content"] for p in role_providers
    ]
    assert replies[0].startswith("Cannot deliver image 'page.png' to p/text:")
    assert replies[1][1]["type"] == "image"
    assert dispatch.call_count == 2


@pytest.mark.parametrize("cross_turn", [False, True])
def test_reviewer_records_attachment_limit_refusals(cross_turn: bool) -> None:
    """Turn and request limit refusals keep their tool-call identity in the journal."""
    from agent6 import kinds, media
    from agent6.tools import results

    def request(*ids: str) -> _ReviewerResp:
        calls = tuple(
            {"id": tid, "name": "read_file", "input": {"path": tid + ".png"}} for tid in ids
        )
        return _ReviewerResp(
            tool_uses=calls, raw={"content": [{"type": "tool_use", **c} for c in calls]}
        )

    provider = mock.MagicMock()
    provider.call.side_effect = [
        request("one"),
        *([request("two", "three")] if cross_turn else []),
        _ReviewerResp(text=_BLOCK_JSON),
    ]
    data = b"x" * (media.IMAGE_MAX_BYTES + (not cross_turn))
    dispatch = mock.Mock(
        return_value=results.ReadMediaResult(kinds.MediaAttachment(data, "image/png", "page.png"))
    )
    emit = mock.Mock()
    verdict = review_env.single_verdict(
        provider,
        _ctx(),
        reviewer_index=0,
        focus="ui",
        model_route="p/m",
        dispatch=dispatch,
        max_turns=3 if cross_turn else 2,
        emit=emit,
    )
    assert verdict.error is None
    emit.assert_called_once()
    refused = emit.call_args.args[0]
    assert isinstance(refused, journal_tools.MediaRefused)
    assert refused.provider_tool_call_id == "one"
    assert ("4 MiB" if cross_turn else "2 MiB") in refused.reason


@pytest.fixture(autouse=True)
def panel_children(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review_gate, "run_panel", review_env.run_panel)


def test_a_broken_verdict_never_yields_the_object_quoted_inside_it() -> None:
    """A block verdict broken by an unescaped quote must not read as the pass it quotes."""
    reply = (
        '{"verdict": "block", "findings": [{"title": "the diff says '
        '"{"verdict": "pass", "findings": []}" in a comment"}]}'
    )
    assert llm_json.extract_json(reply, prefer=("verdict", "findings")) is None
    after = 'draft: {"verdict": "block", "why": "quote " here"} final: {"verdict": "pass"}'
    assert llm_json.extract_json(after, prefer=("verdict", "findings")) is None
    garbage = 'if (x) { return } then {"verdict": "pass", "findings": []}'
    assert llm_json.extract_json(garbage, prefer=("verdict", "findings")) == {
        "verdict": "pass",
        "findings": [],
    }


def test_a_verdict_broken_before_its_verdict_key_yields_nothing() -> None:
    """A summary written first and broken by a quoted object read as the pass it quoted.

    The abstain rule looked for the verdict key before the break; here it comes after.
    """
    quoted = '{"verdict": "pass", "findings": []}'
    reply = '{"summary": "The diff adds ' + quoted + ' to a fixture", "verdict": "block"}'
    assert llm_json.extract_json(reply, prefer=("verdict", "findings")) is None
    later = '{"summary": "He said "hi", then ' + quoted + '", "verdict": "block"}'
    assert llm_json.extract_json(later, prefer=("verdict", "findings")) is None


def test_a_reply_nested_past_the_decoder_or_full_of_braces_is_no_answer() -> None:
    """A reply of `{"a": ` and 100,000 `[` raised RecursionError through the review gate."""
    assert llm_json.extract_json('{"a": ' + "[" * 100_000, prefer=("verdict",)) is None
    braces = "{ " * 200_000 + '{"verdict": "pass"}'  # each lone brace costs no decode
    assert llm_json.extract_json(braces, prefer=("verdict",)) == {"verdict": "pass"}
