from __future__ import annotations

import contextlib
import dataclasses
import json
import pathlib
import time
from collections.abc import Generator
from typing import Any

import httpx2
import pytest

from agent6 import budget, kinds
from agent6.app import conversation_state, role_providers
from agent6.app.session import runtime as session_runtime
from agent6.config import harness_config, provider_config, secret_store
from agent6.config import model as config_model
from agent6.harness.review import gate as review_gate
from agent6.harness.review import panel as review_panel
from agent6.models import cache as models_cache
from agent6.models import listing_store
from agent6.providers import (
    anthropic,
    oauth,
    oauth_protocol,
    openai,
    provider_calls,
    provider_types,
    responses,
    stream_lifecycle,
    transport,
)
from agent6.sessions import event_log
from tests import child_env, review_env, review_traces


def _session(
    tmp_path: pathlib.Path, cfg: config_model.Config | None = None
) -> session_runtime.SessionProviders:
    cfg = cfg or config_model.Config.model_validate(
        {
            "providers": {
                "work": {
                    "backend": "openai",
                    "auth_style": "none",
                    "extra_headers": {
                        "x-conversation": {"template": "{conversation_id}"},
                        "x-first": {"template": "{is_first_turn}"},
                    },
                }
            },
            "models": {"default": {"model": "work/shared"}},
            "review": {
                "when": "finish",
                "reviewers": [{"focus": "security"}, {"focus": "security"}],
            },
        }
    )
    providers = session_runtime.build_session_providers(
        cfg,
        role="worker",
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
        transcript_sink=provider_types.TranscriptSink(
            tmp_path / "transcripts", objects_dir=tmp_path / "objects"
        ),
        conversations=conversation_state.Conversations(
            path=tmp_path / conversation_state.FILE_NAME
        ),
    )
    return providers


def _mock_http(monkeypatch: pytest.MonkeyPatch, *, reject_temperature: bool = False) -> None:
    def response(content: bytes, *, streaming: bool) -> httpx2.Response:
        body = json.loads(content)
        if reject_temperature and "temperature" in body:
            return httpx2.Response(400, json={"error": "temperature is unsupported"})
        text = '{"verdict":"pass","findings":[],"summary":"ok"}'
        usage = {"prompt_tokens": 10, "completion_tokens": 5}
        if streaming:
            chunks: list[dict[str, Any]] = [
                {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": usage},
            ]
            data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            return httpx2.Response(200, text=data + "data: [DONE]\n\n")
        return httpx2.Response(
            200,
            json={
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": usage,
            },
        )

    def post(_url: str, *, content: bytes, **_kwargs: Any) -> httpx2.Response:
        return response(content, streaming=False)

    @contextlib.contextmanager
    def stream(
        _method: str, _url: str, *, content: bytes, **_kwargs: Any
    ) -> Generator[httpx2.Response]:
        yield response(content, streaming=True)

    monkeypatch.setattr(transport, "http_post", post)
    monkeypatch.setattr(stream_lifecycle, "http_stream", stream)


def _events(tmp_path: pathlib.Path, kind: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (tmp_path / "logs.jsonl").read_text().splitlines()]
    return [row for row in rows if row["type"] == kind]


def _transcripts(tmp_path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(path.read_text()) for path in (tmp_path / "transcripts").glob("*.json")]


def test_review_requests_belong_to_real_distinct_reviewer_sessions(
    short_repo: pathlib.Path,
) -> None:
    """Reviewers with one focus have distinct sessions, conversations and bound call transcripts."""
    repo = short_repo / "origin"
    child_env.init_repo(repo)
    directory = child_env.create_record(repo, "parent")
    with review_traces.server("pass") as (url, calls):
        cfg = child_env.config(url)
        cfg = cfg.model_copy(
            update={
                "review": cfg.review.model_copy(
                    update={
                        "reviewers": tuple(
                            harness_config.ReviewerConfig(focus="security") for _ in range(2)
                        ),
                    }
                )
            }
        )
        executor = child_env.dispatcher(
            repo,
            directory,
            cfg,
            budget.BudgetTracker(max_usd=10, max_tokens_fallback=10000, max_plan_points=20),
        )
        target = executor.chain.review_target()
        assert target is not None
        target = executor.chain.retain_review_target(target, directory.name)
        reviewers = role_providers.resolve_reviewers(cfg)
        result = review_gate.run_panel(
            reviewers,
            review_panel.ReviewContext(task="review", diff=""),
            target=target,
            executor=executor,
            block_on="none",
            min_blocking_models=2,
            panel_id="panel-a",
            max_turns=2,
            tools=review_env.READING_TOOLS,
            concurrency=2,
        )
        assert [s.verdict for s in result.per_reviewer] == ["pass", "pass"], result
        assert len(calls) == 2
        child_dirs = [
            directory.parent.parent / "reviewers" / s.session_id for s in result.per_reviewer
        ]
        requests = [r for child in child_dirs for r in _events(child, "provider.request")]
        logical = [r for child in child_dirs for r in _events(child, "model.call")]
        transcripts = [r for child in child_dirs for r in _transcripts(child)]
        assert len(requests) == len(logical) == len(transcripts) == 2
        assert {r["actor"] for r in (*requests, *logical, *transcripts)} == {"reviewer:security"}
        assert {r["reviewer_index"] for r in requests} == {0, 1}
        assert {r["panel_id"] for r in requests} == {"panel-a"}
        assert len({r["model_call_id"] for r in requests}) == 2
        by_id = {r["request_id"]: r for r in requests}
        for transcript in transcripts:
            request = by_id[transcript["request_id"]]
            assert transcript["model_call_id"] == request["model_call_id"]
        assert len({r["execution_id"] for r in logical}) == 2
        # A repeated identity never buys replacement children or another grant.
        repeated = review_gate.run_panel(
            reviewers,
            review_panel.ReviewContext(task="review", diff=""),
            target=target,
            executor=executor,
            block_on="none",
            min_blocking_models=2,
            panel_id="panel-a",
            max_turns=2,
            tools=review_env.READING_TOOLS,
            concurrency=2,
        )
        assert repeated.abstaining_reviewer_count == 2 and len(calls) == 2


def test_summarizer_call_keeps_its_actor_on_the_shared_model_route(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The journal and transcript distinguish a summary from a reply on the worker's route."""
    _mock_http(monkeypatch)
    providers = _session(tmp_path)
    assert providers.summarizer_provider is not None
    providers.summarizer_provider.call(
        system="summarize", messages=[], text_delta_callback=lambda _: None
    )
    providers.close()

    (transcript,) = _transcripts(tmp_path)
    for kind in (
        "model.call",
        "provider.request",
        "model.text_delta",
        "model.attempt",
        "model.result",
    ):
        (row,) = _events(tmp_path, kind)
        assert row.get("actor") == "helper:summarizer", row
        assert row["model_call_id"] == transcript["model_call_id"]
    assert transcript["actor"] == "helper:summarizer"


@pytest.mark.parametrize("actor", ["worker", "helper:summarizer"])
def test_worker_request_and_transcript_carry_call_id_without_reviewer_fields(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, actor: str
) -> None:
    """The worker's streamed call and a helper's whole one use the same join, with no review id."""
    _mock_http(monkeypatch)
    providers = _session(tmp_path)
    provider = providers.provider if actor == "worker" else providers.summarizer_provider
    assert provider is not None
    provider.call(system="s", messages=[])
    assert bool(_events(tmp_path, "model.text_delta")) is (actor == "worker")
    (call,) = _events(tmp_path, "model.call")
    (request,) = _events(tmp_path, "provider.request")
    (transcript,) = _transcripts(tmp_path)
    assert request.get("model_call_id") == call["model_call_id"]
    assert request["actor"] == call["actor"] == transcript["actor"] == actor
    assert transcript["model_call_id"] == call["model_call_id"]
    assert transcript["request_id"] == request["request_id"]
    assert "panel_id" not in request and "reviewer_index" not in request
    providers.close()


def _entry(name: str, entry: dict[str, Any], *, effort: str = "auto") -> config_model.Config:
    """Return a config whose one model runs on one provider entry."""
    return config_model.Config.model_validate(
        {
            "providers": {name: entry},
            "models": {"default": {"model": f"{name}/claude-sonnet-5-6", "effort": effort}},
            "review": {"when": "never"},
        }
    )


def _list(name: str, cfg: config_model.Config) -> None:
    """Cache a listing that gives the model 128,000 output tokens, as a fetch writes it."""
    models = {"claude-sonnet-5-6": 128_000}
    listing = models_cache.Listing(list(models), {}, {}, {}, output=models)
    models_cache._write_cache(listing_store.cache_path(name), listing, cfg.providers[name])


@pytest.mark.parametrize("effort", ["auto", "off", "max"])
def test_an_anthropic_session_says_the_most_output_its_model_takes(
    tmp_path: pathlib.Path, effort: str
) -> None:
    """The number is the listing's, or one that every Claude model takes, at every effort."""
    cfg = _entry("mine", {"backend": "anthropic", "auth_style": "none"}, effort=effort)
    unlisted = _session(tmp_path, cfg).provider
    said = provider_types.MaxOutputTokens(32_000, listed=False)
    assert provider_calls.max_output_tokens(unlisted) == said
    _list("mine", cfg)
    said = provider_types.MaxOutputTokens(128_000, listed=True)
    assert provider_calls.max_output_tokens(_session(tmp_path, cfg).provider) == said


@pytest.mark.parametrize(
    "entry",
    [
        {"backend": "openai", "base_url": "https://models.example/v1", "auth_style": "none"},
        {"backend": "responses", "base_url": "https://models.example/v1", "auth_style": "none"},
        {"backend": "chatgpt"},
        {"backend": "claude_code"},
    ],
    ids=lambda entry: entry["backend"],
)
def test_a_session_on_another_backend_says_no_maximum(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, entry: dict[str, Any]
) -> None:
    """The worker's cap on these routes stays its own, also with a number in the listing."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    grant = oauth.stored_grant_for(
        oauth_protocol.TokenGrant("AT0", "RT1", 3600),
        provider_config.ChatGPTProviderEntry(backend="chatgpt"),
        now=time.time(),
    )
    secret_store.save_oauth_grant("mine", dataclasses.replace(grant, account_id="acct-1"))
    cfg = _entry("mine", entry)
    _list("mine", cfg)
    assert provider_calls.max_output_tokens(_session(tmp_path, cfg).provider) is None


@pytest.mark.parametrize(
    ("name", "entry", "setting"),
    [
        ("anthropic", {"backend": "anthropic"}, "providers.anthropic.extra_body.max_tokens"),
        (
            "gateway",
            {"backend": "openai", "base_url": "https://models.example/v1"},
            "providers.gateway.extra_body.max_tokens",
        ),
        ("api", {"backend": "responses", "base_url": "https://models.example/v1"}, ""),
        (
            "api",
            {
                "backend": "responses",
                "base_url": "https://models.example/v1",
                "extra_body": {"max_output_tokens": 9000},
            },
            "providers.api.extra_body.max_output_tokens",
        ),
        ("chatgpt", {"backend": "chatgpt"}, ""),
        ("claude", {"backend": "claude_code"}, ""),
    ],
    ids=lambda value: value["backend"] if isinstance(value, dict) else "",
)
def test_a_route_names_the_key_that_sets_its_output_cap(
    name: str, entry: dict[str, Any], setting: str
) -> None:
    """A route whose replies no setting caps names none: a key would do nothing, or not load."""
    cfg = _entry(name, entry)
    assert role_providers.output_cap_setting(cfg, cfg.models.resolve("worker")) == setting
    assert role_providers._call_settings(cfg, "worker").output_cap_setting == setting
    assert role_providers.output_cap_setting(cfg, None) == ""
    if setting:  # the config loads with the key: agent6 owns the cap of `chatgpt`
        _entry(name, {**entry, "extra_body": {setting.rpartition(".")[2]: 9000}})


def test_each_output_cap_key_is_a_request_path_of_its_backend() -> None:
    """A key off the paths would be sent beside the cap that agent6 writes."""
    modules = {"anthropic": anthropic, "openai": openai, "responses": responses}
    for backend, module in modules.items():
        assert module.OUTPUT_CAP_KEY in kinds.SETTING_WIRE_PATHS[backend]["output_cap"]
