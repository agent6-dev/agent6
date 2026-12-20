"""Read the serialized worker requests and the run's end after a provider reply."""

from __future__ import annotations

import json
import pathlib
from typing import Any
from unittest import mock

import httpx2
import pytest

from agent6.app import role_providers
from agent6.app.parallel import children
from agent6.app.session import setup
from agent6.config import model, validation
from agent6.harness import loop_snapshot, provider_call
from agent6.providers import transport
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
            '[[review.reviewers]]\nfocus = "tests"\nmodel = "plan/m"\ntemperature = 0.1',
            "review.reviewers.0",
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


def test_child_dispatch_refuses_worker_temperature_on_a_plan_route() -> None:
    cfg = model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai"}, "plan": {"backend": "chatgpt"}},
            "models": {"worker": {"model": "p/m", "temperature": 0.2}},
        }
    )
    with pytest.raises(validation.ConfigError) as error:
        children.child_settings(cfg, ["plan/example"])
    assert str(error.value) == (
        'models.worker.temperature = 0.2 reaches plan/example on backend "chatgpt", which has no '
        "temperature field; remove it, or set it only on roles whose provider takes it"
    )
