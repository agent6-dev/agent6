"""Read the serialized worker requests and the run's end after a provider reply."""

from __future__ import annotations

import json
import pathlib
from typing import Any
from unittest import mock

import httpx2

from agent6.app import role_providers
from agent6.app.session import setup
from agent6.config import model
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
