# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`extra_headers` templates: the grammar refuses at load, facts render per request class."""

from __future__ import annotations

import json
import pathlib
from typing import Any
from unittest import mock

import httpx2
import pydantic
import pytest

from agent6 import __version__, kinds
from agent6 import budget as agent6_budget
from agent6.app import conversation_state, role_providers
from agent6.config import model as config_model
from agent6.config import provider_config, secret_store, validation
from agent6.models import cache
from agent6.providers import oauth, oauth_protocol, provider_types, request_headers, transport

_HEX32 = "0123456789abcdef"


def _entry(headers: dict[str, Any], **extra: Any) -> provider_config.OpenAIProviderEntry:
    return provider_config.OpenAIProviderEntry.model_validate(
        {
            "backend": "openai",
            "base_url": "https://m.example/v1",
            "extra_headers": headers,
            **extra,
        }
    )


def _context(**overrides: Any) -> request_headers.RequestContext:
    fields: dict[str, Any] = {
        "conversation_id": "sid-1",
        "is_first_turn": True,
        "is_subagent": False,
        "initiator": "user",
    }
    return request_headers.RequestContext(**{**fields, **overrides})


def test_a_literal_string_stays_literal_and_rides_the_api_classes_only() -> None:
    """Braces in an existing header string are text; the string never reaches an issuer."""
    hs = request_headers.HeaderSet.from_config(_entry({"X-A": "{request_id}"}).extra_headers)
    assert hs.render(request_headers.plain_facts("inference")) == {"x-a": "{request_id}"}
    assert hs.render(request_headers.plain_facts("models")) == {"x-a": "{request_id}"}
    assert hs.render(request_headers.plain_facts("oauth")) == {}
    assert hs.render(request_headers.plain_facts("exchange")) == {}


@pytest.mark.parametrize(
    ("headers", "word"),
    [
        ({"authorization": "Bearer x"}, "transport owns"),
        ({"Cookie": "a=b"}, "transport owns"),
        ({"API-Key": "x"}, "transport owns"),
        ({"x-t": {"template": "a\nb"}}, "control character"),
        ({"x-t": {"template": "caf\u00e9 {model}"}}, "control character"),
        ({"X-A": "1", "x-a": "2"}, "same header twice"),
        ({"x-a": "bad\r\nvalue"}, "control character"),
        ({"bad name": "v"}, "not a valid header name"),
        ({"x-t": {"template": "{model.attr}"}}, "fact name and nothing else"),
        ({"x-t": {"template": "{model:>5}"}}, "fact name and nothing else"),
        ({"x-t": {"template": "{model!r}"}}, "fact name and nothing else"),
        ({"x-t": {"template": "{model[0]}"}}, "fact name and nothing else"),
        ({"x-t": {"template": "{}"}}, "fact name and nothing else"),
        ({"x-t": {"template": "{home}"}}, "no such fact"),
        ({"x-t": {"template": "{model"}}, "does not parse"),
        ({"x-t": {"template": "a}b"}}, "does not parse"),
        ({"x-t": {"template": "{conversation_id}", "targets": ["oauth"]}}, "model-call fact"),
        ({"x-t": {"template": "x", "when": "has_images", "targets": ["oauth"]}}, "inference only"),
        ({"x-t": {"template": "x", "targets": ["models", "models"]}}, "repeats"),
        ({"x-t": {"template": "x", "targets": []}}, "at least 1"),
        ({"x-t": {"template": "x", "extra": "y"}}, "extra"),
    ],
)
def test_an_unsendable_header_map_refuses_at_load(headers: dict[str, Any], word: str) -> None:
    with pytest.raises(pydantic.ValidationError, match=word):
        _entry(headers)


@pytest.mark.parametrize("backend", ["anthropic", "chatgpt", "openai", "responses"])
@pytest.mark.parametrize("target", ["exchange", "oauth"])
def test_a_credential_header_target_requires_an_oauth_setting(backend: str, target: str) -> None:
    """An API key or ChatGPT's fixed sign-in cannot render configured-issuer headers."""
    with pytest.raises(pydantic.ValidationError) as exc:
        config_model.Config.model_validate(
            {
                "providers": {
                    "work": {
                        "backend": backend,
                        "base_url": "https://m.example/v1",
                        "api_key_env": None if backend == "chatgpt" else "WORK_KEY",
                        "extra_headers": {
                            "x-static": "literal",
                            "X-Trace": {
                                "template": "{request_id}",
                                "targets": ["inference", target],
                            },
                        },
                    }
                }
            }
        )
    assert exc.value.errors()[0]["msg"] == (
        f"Value error, extra_headers.X-Trace targets {target!r}, but the entry has no oauth setting"
    )


@pytest.mark.parametrize("target", ["exchange", "oauth"])
def test_a_configured_issuer_accepts_a_credential_header_target(target: str) -> None:
    """The issuer setting permits credential targets alongside API targets."""
    entry = _entry(
        {
            "x-static": "literal",
            "X-Trace": {"template": "{request_id}", "targets": ["inference", target]},
        },
        oauth={
            "issuer": "https://login.example",
            "client_id": "c",
            "device_authorization_endpoint": "https://login.example/device",
            "token_endpoint": "https://login.example/token",
        },
    )
    hs = request_headers.HeaderSet.from_config(entry.extra_headers)
    facts = request_headers.plain_facts(target)
    assert hs.render(facts) == {"x-trace": facts.request_id}


@pytest.mark.parametrize("name", ["chatgpt-account-id", "originator", "session-id"])
@pytest.mark.parametrize("target", ["exchange", "oauth"])
def test_chatgpt_reserved_headers_stay_reserved_for_credential_targets(
    name: str, target: str
) -> None:
    """A credential target cannot bypass ChatGPT's reserved-header refusal."""
    with pytest.raises(pydantic.ValidationError, match=f"may not set {name}: the transport owns"):
        config_model.Config.model_validate(
            {
                "providers": {
                    "work": {
                        "backend": "chatgpt",
                        "extra_headers": {name: {"template": "{request_id}", "targets": [target]}},
                    }
                }
            }
        )


def test_session_id_template_refuses_at_load_with_the_conversation_fact(
    tmp_path: pathlib.Path,
) -> None:
    """The session_id placeholder refuses at load and names conversation_id as its replacement."""
    path = tmp_path / "agent6.toml"
    path.write_text(
        "[agent6]\nconfig_version = 1\n"
        '[providers.work]\nbackend = "openai"\nbase_url = "https://m.example/v1"\n'
        '[providers.work.extra_headers.x-conversation]\ntemplate = "{session_id}"\n',
        encoding="utf-8",
    )
    with pytest.raises(validation.ConfigError, match=r"\{session_id\}.*\{conversation_id\}"):
        config_model.load_config(path)


def test_every_fact_renders_for_the_class_that_has_it() -> None:
    entry = _entry(
        {
            "x-id": {"template": "{request_id}"},
            "x-ver": {"template": "agent6/{agent6_version}", "targets": ["inference", "models"]},
            "x-sess": {"template": "{conversation_id}"},
            "x-model": {"template": "{model}"},
            "x-init": {"template": "{initiator}"},
            "x-first": {"template": "{is_first_turn}"},
            "x-sub": {"template": "{is_subagent}"},
            "x-tools": {"template": "{has_tool_results}"},
            "x-vision": {"template": "true", "when": "has_images"},
            "x-brace": {"template": "{{literal}}"},
        }
    )
    hs = request_headers.HeaderSet.from_config(entry.extra_headers)
    facts = request_headers.call_facts("m1", (True, False), _context()).attempt()
    rendered = hs.render(facts)
    assert rendered.pop("x-id") == facts.request_id and len(facts.request_id) == 32
    assert rendered == {
        "x-ver": f"agent6/{__version__}",
        "x-sess": "sid-1",
        "x-model": "m1",
        "x-init": "user",
        "x-first": "true",
        "x-sub": "false",
        "x-tools": "true",
        "x-brace": "{literal}",
    }
    with_image = request_headers.call_facts("m1", (False, True), _context()).attempt()
    assert hs.render(with_image)["x-vision"] == "true"
    listing = hs.render(request_headers.plain_facts("models"))
    assert set(listing) == {"x-ver"}  # the model-call facts are not the listing's to render


def test_body_facts_read_the_serialized_request_per_format() -> None:
    assert request_headers.openai_body_facts(
        {
            "messages": [
                {"role": "tool", "content": "ok"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]},
            ]
        }
    ) == (True, True)
    assert request_headers.openai_body_facts({"messages": [{"role": "user", "content": "hi"}]}) == (
        False,
        False,
    )
    assert request_headers.anthropic_body_facts(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t",
                            "content": [{"type": "image", "source": {}}],
                        }
                    ],
                }
            ]
        }
    ) == (True, True)
    assert request_headers.responses_body_facts(
        {
            "input": [
                {"type": "function_call_output", "call_id": "c", "output": "ok"},
                {"role": "user", "content": [{"type": "input_image", "image_url": "x"}]},
            ]
        }
    ) == (True, True)


def test_every_attempt_mints_its_own_request_id_and_reports_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A credential recovery retries the call: two attempts, two ids, two `provider.request`s."""
    hs = request_headers.HeaderSet.from_config(
        _entry({"x-id": {"template": "{request_id}"}}).extra_headers
    )
    seen: list[str] = []
    observed: list[request_headers.RequestFacts] = []

    class _Unauthorized:
        status_code = 401
        text = "{}"
        content = b"{}"
        headers = httpx2.Headers()

    def fake_post(url: str, *, headers: dict[str, str], **_kw: Any) -> _Unauthorized:
        seen.append(headers["x-id"])
        return _Unauthorized()

    class _Cred:
        def token(self) -> str:
            return "t"

        def invalidate(self, status: int, rejected_bearer: str) -> bool:
            return True

    monkeypatch.setattr(transport, "http_post", fake_post)
    call = transport.ProviderCall(
        api_label="OpenAI",
        backend="openai",
        url="https://api.test/v1/chat/completions",
        body={"model": "m"},
        timeout_s=5.0,
        api_key="",
        credential=_Cred(),
        transcript_sink=None,
        budget=None,
        route=kinds.ModelRoute("", "m"),
        facts=request_headers.call_facts("m", (False, False), _context(observe=observed.append)),
        build_headers=lambda token, facts: hs.render(facts),
        adapt_400=lambda _s, _t, _b: False,
        adapt_attempts=0,
        require_metered=lambda _d: None,
        parse=lambda _d: _resp(),
    )
    with pytest.raises(provider_types.ProviderError, match="401"):
        call.run()
    assert len(seen) == 2 and seen[0] != seen[1]
    assert [f.request_id for f in observed] == seen
    assert all(f.target == "inference" and f.model == "m" for f in observed)


def _resp() -> provider_types.ProviderResponse:
    return provider_types.ProviderResponse(
        text="",
        tool_uses=(),
        stop_reason="end_turn",
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={},
    )


def test_a_conversation_persists_across_a_resume_and_starts_new_on_a_fork(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "s1" / conversation_state.FILE_NAME
    path.parent.mkdir()
    first = conversation_state.Conversations(path=path)
    ctx = first.context("worker", "work", initiator="user")
    assert ctx.is_first_turn and not ctx.is_subagent and len(ctx.conversation_id) == 32
    first.completed("worker", "work")
    resumed = conversation_state.Conversations(path=path)
    again = resumed.context("worker", "work", initiator="agent")
    assert again.conversation_id == ctx.conversation_id and again.is_first_turn is False
    other = resumed.context("reviewer:security", "work", initiator="agent")
    assert other.conversation_id != ctx.conversation_id and other.is_first_turn
    forked = conversation_state.Conversations(path=tmp_path / "s2" / conversation_state.FILE_NAME)
    assert forked.context("worker", "work", initiator="user").conversation_id != ctx.conversation_id
    child = conversation_state.Conversations(is_subagent=True)
    assert child.context("worker", "work", initiator="user").is_subagent
    assert child.path is None  # a path-less state writes nothing


class _Inner:
    """A provider that records its context and reports one attempt through it."""

    def __init__(self) -> None:
        self.contexts: list[request_headers.RequestContext] = []

    def call(self, **kw: Any) -> provider_types.ProviderResponse:
        context = kw["context"]
        assert isinstance(context, request_headers.RequestContext)
        self.contexts.append(context)
        if context.observe is not None:
            context.observe(request_headers.call_facts("m", (False, False), context).attempt())
        return _resp()


def _instrumented(inner: _Inner) -> role_providers.InstrumentedProvider:
    return role_providers.InstrumentedProvider(
        inner=inner,
        actor="worker",
        model="m",
        provider_name="work",
        events=mock.MagicMock(),
        budget=agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
    )


def test_the_instrumented_provider_fills_the_context_and_reports_each_attempt() -> None:
    """A caller names the initiator; the conversation supplies the id and the turn state."""
    inner = _Inner()
    wrapped = _instrumented(inner)
    task = [{"role": "user", "content": "do the task"}]
    wrapped.call(
        system="s", messages=task, context=request_headers.RequestContext.initiated_by("user")
    )
    wrapped.call(
        system="s", messages=task, context=request_headers.RequestContext.initiated_by("agent")
    )
    wrapped.call(system="s", messages=task)
    first, second, third = inner.contexts
    assert (first.initiator, first.is_first_turn) == ("user", True)
    assert (second.initiator, second.is_first_turn) == ("agent", False)
    assert third.initiator == "agent" and len(third.conversation_id) == 32
    assert first.conversation_id == second.conversation_id == third.conversation_id
    events = wrapped.events
    assert isinstance(events, mock.MagicMock)
    requests = [
        c.args[0].model_dump(exclude_unset=True)
        for c in events.emit.call_args_list
        if c.args[0].TYPE == "provider.request"
    ]
    assert len(requests) == 3
    assert {request["actor"] for request in requests} == {"worker"}
    assert requests[0]["provider"] == "work" and requests[0]["target"] == "inference"
    assert len(requests[0]["request_id"]) == 32
    assert "x-" not in str(requests[0])  # no header value rides the event


def test_a_call_outside_a_conversation_keeps_its_model_and_body_facts() -> None:
    entry = _entry(
        {
            "x-sess": {"template": "{conversation_id}"},
            "x-first": {"template": "{is_first_turn}"},
            "x-init": {"template": "{initiator}"},
            "x-id": {"template": "{request_id}"},
            "x-model": {"template": "{model}"},
            "x-tools": {"template": "{has_tool_results}"},
        }
    )
    hs = request_headers.HeaderSet.from_config(entry.extra_headers)
    rendered = hs.render(request_headers.call_facts("m", (True, False), None).attempt())
    assert set(rendered) == {"x-id", "x-model", "x-tools"}
    assert (rendered["x-model"], rendered["x-tools"]) == ("m", "true")
    # A partial context names the initiator only; the conversation facts stay out.
    partial = request_headers.RequestContext.initiated_by("user")
    rendered = hs.render(request_headers.call_facts("m", (False, False), partial).attempt())
    assert set(rendered) == {"x-id", "x-model", "x-tools", "x-init"}
    assert rendered["x-init"] == "user"


def test_resume_converts_the_route_id_and_completed_count(tmp_path: pathlib.Path) -> None:
    """A numeric id and a count stored as text still identify a continuing conversation."""
    path = tmp_path / conversation_state.FILE_NAME
    path.write_text('{"routes": {"worker@work": {"id": 17, "completed": "2"}, "other": []}}')
    resumed = conversation_state.Conversations(path=path)
    ctx = resumed.context("worker", "work", initiator="agent")
    assert ctx.conversation_id == "17" and not ctx.is_first_turn
    resumed.completed("worker", "work")
    assert json.loads(path.read_text()) == {"routes": {"worker@work": {"id": "17", "completed": 3}}}


@pytest.mark.parametrize("count", ['"x"', "null", "1e400"])
def test_a_malformed_conversation_file_starts_empty(tmp_path: pathlib.Path, count: str) -> None:
    """One unreadable count discards every route, including those already read."""
    path = tmp_path / conversation_state.FILE_NAME
    path.write_text(
        '{"routes": {"worker@work": {"id": "abc", "completed": 1}, '
        '"other@work": {"id": "def", "completed": ' + count + "}}}"
    )
    ctx = conversation_state.Conversations(path=path).context("worker", "work", initiator="agent")
    assert ctx.is_first_turn and ctx.conversation_id != "abc"


def test_an_oauth_targeted_template_reaches_the_token_endpoint_and_a_literal_does_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "work": {
                    "backend": "openai",
                    "base_url": "https://m.example/v1",
                    "extra_headers": {
                        "x-static": "literal",
                        "user-agent": {
                            "template": "agent6/{agent6_version}",
                            "targets": ["oauth", "exchange"],
                        },
                    },
                    "oauth": {
                        "issuer": "https://login.example",
                        "client_id": "c",
                        "device_authorization_endpoint": "https://login.example/device",
                        "token_endpoint": "https://login.example/token",
                    },
                }
            }
        }
    )
    entry = cfg.providers["work"]
    assert isinstance(entry, provider_config.OpenAIProviderEntry)
    secret_store.save_oauth_grant(
        "work",
        secret_store.StoredGrant(
            binding=oauth.binding_fingerprint(entry),
            access_token="AT1",
            refresh_token="RT1",
            issued_at=1_000.0,
            expires_at=4_600.0,
            exchange_access_token="",
            exchange_issued_at=0.0,
            exchange_expires_at=None,
        ),
    )
    posted: list[dict[str, str] | None] = []

    def fake_post(
        url: str, data: dict[str, str], timeout_s: float, headers: dict[str, str] | None = None
    ) -> Any:
        posted.append(headers)

        class _R:
            status_code = 200
            text = "{}"
            content = b'{"access_token": "AT2", "expires_in": 3600}'
            headers = httpx2.Headers()

        return _R()

    monkeypatch.setattr(oauth_protocol, "post_form", fake_post)
    cred = oauth.OAuthCredential("work", entry, now=lambda: 4_590.0)  # inside the skew: refresh
    assert cred.token() == "AT2"
    assert posted == [{"user-agent": f"agent6/{__version__}"}]


def test_the_listing_renders_its_own_class(tmp_path: pathlib.Path) -> None:
    entry = _entry(
        {
            "x-static": "literal",
            "x-req": {"template": "{request_id}", "targets": ["models"]},
            "x-model": {"template": "{model}"},
        }
    )
    _url, headers = cache._models_endpoint(entry, "k")
    assert headers["x-static"] == "literal" and len(headers["x-req"]) == 32
    assert "x-model" not in headers and headers["authorization"] == "Bearer k"


def test_a_changed_header_rebinds_the_grant() -> None:
    issuer = {
        "issuer": "https://l.example",
        "client_id": "c",
        "token_endpoint": "https://l.example/t",
        "device_authorization_endpoint": "https://l.example/d",
    }
    base = _entry({}, oauth=issuer)
    changed = _entry({"x-route": "b"}, oauth=issuer)
    assert oauth.binding_fingerprint(base) != oauth.binding_fingerprint(changed)


def test_the_config_reference_documents_the_template_table() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gen_config", pathlib.Path(__file__).resolve().parents[2] / "docs" / "gen_config.py"
    )
    assert spec is not None and spec.loader is not None
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    rows = gen.leaves()
    for leaf in ("template", "targets", "when"):
        assert f"providers.<name>.extra_headers.<name>.{leaf}" in rows
