"""Read the serialized worker requests and the run's end after a provider reply."""

from __future__ import annotations

import json
import pathlib
from typing import Any
from unittest import mock

import httpx2
import pytest

from agent6 import kinds
from agent6.app import role_providers
from agent6.app.parallel import child_runtime
from agent6.app.session import setup
from agent6.config import model, validation
from agent6.harness import loop_snapshot, provider_call
from agent6.providers import provider_types, request_headers, transport
from agent6.sessions import event_log
from agent6.tools import dispatch
from tests.unit import test_harness


def _run(
    root: pathlib.Path, cfg: model.Config, replies: list[httpx2.Response]
) -> tuple[loop_snapshot.SessionResult, list[dict[str, Any]]]:
    requests: list[dict[str, Any]] = []
    events = event_log.EventSink(root / "logs.jsonl")
    provider = role_providers.build_role_provider(
        cfg, "worker", transcript_sink=None, budget=setup.budget_tracker(cfg), events=events
    )
    worker = test_harness._wf(
        root,
        config=cfg,
        provider=provider,
        dispatcher=dispatch.ToolDispatcher(root=root, config=cfg),
        events=events,
        call=provider_call.CallSettings(temperature=role_providers.role_temperature(cfg, "worker")),
        max_turns=1,
    )

    def post(url: str, *, content: bytes, **kwargs: Any) -> httpx2.Response:
        requests.append(json.loads(content))
        return replies.pop(0)

    with mock.patch.object(transport, "http_post", post):
        result = worker.run("Check the parser.")
    return result, requests


def _config(**settings: object) -> model.Config:
    return model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {"default": {"model": "p/example", **settings}},
        }
    )


def _success() -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{"message": {"content": "Done"}, "finish_reason": "stop"}],
        },
    )


def test_first_request_omits_an_unset_temperature(tmp_path: pathlib.Path) -> None:
    _, (body,) = _run(tmp_path, _config(), [_success()])
    assert "temperature" not in body


@pytest.mark.parametrize("backend", ["chatgpt", "claude_code"])
@pytest.mark.parametrize(
    ("settings", "holder", "value", "target"),
    [
        (
            'temperature = 0.2\n[models.reviewer]\nmodel = "plan/m"',
            "models.default",
            0.2,
            "models.reviewer",
        ),
        (
            '[models.helper]\nmodel = "plan/m"\ntemperature = 0.0',
            "models.helper",
            0.0,
            "models.helper",
        ),
        (
            "[models.reviewer]\ntemperature = 0.1\n"
            '[[review.reviewers]]\nfocus = "tests"\nmodel = "plan/m"',
            "models.reviewer",
            0.1,
            "review.reviewers.0",
        ),
        (
            'temperature = 0.3\n[[review.reviewers]]\nfocus = "tests"\nmodel = "plan/m"',
            "models.default",
            0.3,
            "review.reviewers.0",
        ),
    ],
)
def test_load_refuses_temperature_at_its_source(
    tmp_path: pathlib.Path, backend: str, settings: str, holder: str, value: float, target: str
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        f'[providers.plan]\nbackend = "{backend}"\n[providers.p]\nbackend = "openai"\n'
        f'[models.default]\nmodel = "p/m"\n{settings}\n'
    )
    with pytest.raises(validation.ConfigError) as error:
        model.load_config(path)
    assert (
        f'{holder}.temperature = {value} reaches {target} on backend "{backend}", which has no '
        "temperature field; remove it, or set it only on roles whose provider takes it"
    ) in str(error.value)


@pytest.mark.parametrize(
    ("settings", "target"),
    [
        ('model = "a/claude-test"\neffort = "high"', "models.default"),
        (
            'model = "p/m"\neffort = "low"\n[models.worker]\nmodel = "a/claude-opus-4-8"',
            "models.worker",
        ),
        (
            'model = "a/claude-test"\n[[review.reviewers]]\nfocus = "tests"\neffort = "high"',
            "review.reviewers.0",
        ),
        ('model = "p/m"\neffort = "high"\n[harness.parallel]\njudges = ["a/m"]', "a/m"),
    ],
)
def test_load_refuses_anthropic_thinking_with_temperature(
    tmp_path: pathlib.Path, settings: str, target: str
) -> None:
    """The first call failed instead of identifying the incompatible settings at load."""
    path = tmp_path / "config.toml"
    path.write_text(
        '[providers.a]\nbackend = "anthropic"\n[providers.p]\nbackend = "openai"\n'
        f"[models.default]\ntemperature = 0.0\n{settings}\n"
    )
    with pytest.raises(validation.ConfigError) as error:
        model.load_config(path)
    assert f'models.default.temperature = 0.0 reaches {target} on backend "anthropic"' in str(
        error.value
    )
    # Claude Opus 5.6 refuses `effort = "off"`, so the advice does not offer it.
    assert str(error.value).endswith(" enables thinking. Remove temperature. (type=value_error)")


def test_anthropic_child_checks_the_selected_effort() -> None:
    cfg = model.validate_config(
        {
            "providers": {"a": {"backend": "anthropic"}},
            "models": {"default": {"model": "a/m", "temperature": 0.2, "effort": "off"}},
        }
    )
    for selector in ("high:a/m", "high:worker"):
        with pytest.raises(validation.ConfigError, match=r"models\.default\.temperature"):
            cfg.child_settings(selector)


def test_load_refuses_a_judge_route_that_cannot_take_the_reviewer_temperature() -> None:
    """Such a judge loaded, then ranked nothing: ranking logged that it names no model."""
    with pytest.raises(validation.ConfigError) as error:
        model.validate_config(
            {
                "providers": {"p": {"backend": "openai"}, "plan": {"backend": "chatgpt"}},
                "models": {"default": {"model": "p/m", "temperature": 0.2}},
                "harness": {"parallel": {"judges": ["reviewer", "plan/example"]}},
            }
        )
    assert (
        "harness.parallel.judges: models.default.temperature = 0.2 reaches plan/example on "
        'backend "chatgpt", which has no temperature field'
    ) in str(error.value)


@pytest.mark.parametrize("holder", ["worker", "default"])
def test_child_dispatch_refuses_worker_temperature_on_a_plan_route(holder: str) -> None:
    """A temperature the worker inherits from `models.default` was blamed on `models.worker`."""
    cfg = model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai"}, "plan": {"backend": "chatgpt"}},
            "models": {holder: {"model": "p/m", "temperature": 0.2}},
        }
    )
    with pytest.raises(validation.ConfigError) as error:
        child_runtime.child_settings(cfg, ["plan/example"])
    assert str(error.value) == (
        f'models.{holder}.temperature = 0.2 reaches plan/example on backend "chatgpt", which has '
        "no temperature field; remove it, or set it only on roles whose provider takes it"
    )


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize(
    ("setting", "value", "field", "sent"),
    [("temperature", 0.2, "temperature", 0.2), ("effort", "high", "reasoning", {"effort": "high"})],
)
def test_endpoint_refusal_ends_the_run_with_the_key_and_reason(
    tmp_path: pathlib.Path, status: int, setting: str, value: float | str, field: str, sent: object
) -> None:
    reason = f"Unsupported parameter: {field}"
    failure = httpx2.Response(status, json={"error": {"message": reason}})
    result, (body,) = _run(tmp_path, _config(**{setting: value}), [failure, _success()])
    assert body[field] == sent
    assert result.reason == "provider_error"
    assert result.summary.startswith(
        f"provider error at turn 1 (HTTP {status}): "
        f"request sent {value!r} for models.default.{setting}: "
    )
    assert reason in result.summary


def test_reviewer_refusal_names_the_role_temperature() -> None:
    cfg = model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {
                "default": {"model": "p/m", "temperature": 0.2},
                "reviewer": {"temperature": 0.0},
            },
            "review": {"reviewers": [{"focus": "tests"}]},
        }
    )
    reviewer = role_providers.resolve_reviewers(cfg)[0]
    child = cfg.with_model_settings("reviewer", reviewer.settings)
    provider = role_providers.build_role_provider(
        child, "reviewer", transcript_sink=None, budget=setup.budget_tracker(child)
    )
    with (
        mock.patch.object(
            transport, "http_post", return_value=httpx2.Response(400, text="temperature")
        ),
        pytest.raises(provider_types.ProviderError) as error,
    ):
        provider.call(
            system="s",
            messages=[{"role": "user", "content": "test"}],
            temperature=reviewer.temperature,
            context=request_headers.RequestContext.initiated_by(
                "user", call_context=kinds.CallContext(reviewer_index=0)
            ),
        )
    assert str(error.value).startswith("request sent 0.0 for models.reviewer.temperature: ")
    assert error.value.fatal


def test_extra_body_refusal_does_not_blame_the_replaced_key(tmp_path: pathlib.Path) -> None:
    cfg = model.Config.model_validate(
        {
            "providers": {
                "p": {
                    "backend": "openai",
                    "base_url": "http://localhost:1/v1",
                    "extra_body": {"temperature": 0.8},
                }
            },
            "models": {"default": {"model": "p/m", "temperature": 0.2}},
        }
    )
    result, (body,) = _run(tmp_path, cfg, [httpx2.Response(400, text="unsupported temperature")])
    assert body["temperature"] == 0.8
    assert result.reason == "provider_error" and "request sent" not in result.summary


@pytest.mark.parametrize("param", [None, "max_tokens"])
def test_reasoning_model_keeps_the_output_cap_retry(
    tmp_path: pathlib.Path, param: str | None
) -> None:
    """A reference to reasoning models was mistaken for a refusal of effort."""
    reason = "max_tokens is not supported for reasoning models. Use max_completion_tokens instead."
    failure = httpx2.Response(400, json={"error": {"message": reason, "param": param}})
    _, (first, second) = _run(tmp_path, _config(effort="high"), [failure, _success()])
    cap = first.pop("max_tokens")
    assert second == {**first, "max_completion_tokens": cap}


@pytest.mark.parametrize(
    ("param", "reason"),
    [
        (None, "Item of type 'reasoning' has no following item"),
        (None, "Tool schema missing property 'temperature'"),
        ("reasoning.summary", "Unsupported parameter: reasoning.summary"),
        ("tools[0].parameters", "'temperature' is not supported"),
    ],
)
def test_incidental_sampling_words_keep_the_plain_error(
    tmp_path: pathlib.Path, param: str | None, reason: str
) -> None:
    failure = httpx2.Response(422, json={"error": {"message": reason, "param": param}})
    result, _ = _run(tmp_path, _config(temperature=0.2, effort="high"), [failure])
    assert result.reason == "provider_error" and "request sent" not in result.summary
    rows = [json.loads(line) for line in (tmp_path / "logs.jsonl").read_text().splitlines()]
    (error,) = [row["error"] for row in rows if row["type"] == "provider.fatal"]
    assert error.startswith("OpenAI API error 422:") and reason in error


def test_output_cap_respelling_records_one_retry(tmp_path: pathlib.Path) -> None:
    failure = httpx2.Response(400, text="Use max_completion_tokens instead of max_tokens")
    _, (first, second) = _run(tmp_path, _config(), [failure, _success()])
    cap = first.pop("max_tokens")
    assert second == {**first, "max_completion_tokens": cap}
    rows = [json.loads(line) for line in (tmp_path / "logs.jsonl").read_text().splitlines()]
    (retry,) = [row for row in rows if row["type"] == "provider.retry"]
    assert retry["attempt"] == 1
    assert retry["error"] == "HTTP 400: retrying with max_completion_tokens instead of max_tokens"
