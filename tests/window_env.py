"""A provider that only a `--config` file holds, with its live listing's context window cached."""

from __future__ import annotations

import contextlib
import http.server
import json
import pathlib
from collections.abc import Generator
from typing import override

from agent6.config import layer
from agent6.models import cache
from tests import provider_endpoint

# The one call's whole prompt is 41% of the 100,000 tokens the listing gives its model.
PERCENT = 41
WINDOWS: dict[str, dict[str, object]] = {
    "gateway": {"meta": {"n_ctx": 100_000}},
    "ollama": {"context_length": 200_000},
    "vllm": {"max_model_len": 100_000},
}
START = {"type": "session.start", "mode": "run", "user_task": "t"}


def events(provider: str) -> list[dict[str, object]]:
    """Return one worker call with 41,000 input tokens, including its cache reads."""
    return [
        dict(START),
        {"type": "model.call", "actor": "worker", "provider": provider, "model": "vendor/m"},
        {
            "type": "model.result",
            "actor": "worker",
            "ok": True,
            "input_tokens": 1_000,
            "cache_read_tokens": 40_000,
        },
        {"type": "budget.update", "usd_total": 0.0},
    ]


@contextlib.contextmanager
def serve(
    rows: list[dict[str, object]], loaded: object, *, status: int = 200, location: str = ""
) -> Generator[tuple[str, list[tuple[str, dict[str, str]]]]]:
    """Serve a model list, an `/api/ps` reply and completions, recording requests in order."""
    calls: list[tuple[str, dict[str, str]]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                self.answer(200, {"data": rows})
            else:
                self.answer(status, loaded)

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            message = {"role": "assistant", "content": "Done."}
            self.answer(
                200,
                {
                    "choices": [{"message": message, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 41_000, "completion_tokens": 2},
                },
            )

        def answer(self, code: int, body: object) -> None:
            headers = {key.lower(): value for key, value in self.headers.items()}
            calls.append((f"{self.command} {self.path}", headers))
            self.send_response(code)
            if location and code == 302:
                self.send_header("Location", location)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            text = body if isinstance(body, str) else json.dumps(body)
            self.wfile.write(text.encode())

        @override
        def log_message(self, format: str, *args: object) -> None:
            del format, args

    with provider_endpoint._running(Handler) as url:
        yield url, calls


@contextlib.contextmanager
def listed(directory: pathlib.Path, provider: str) -> Generator[pathlib.Path]:
    """Cache a live listing under the config file and count requests across its readers."""
    rows = [{"id": "vendor/m", **WINDOWS[provider]}]
    loaded = {"models": [{"name": "vendor/m:latest", "context_length": 100_000}]}
    with serve(rows, loaded) as (url, calls):
        path = directory / "gateway.toml"
        path.write_text(
            f'[providers.{provider}]\nbackend = "openai"\nbase_url = "{url}"\n'
            f'[models.default]\nmodel = "{provider}/vendor/m"\n',
            encoding="utf-8",
        )
        entry = layer.load_effective(directory, (path,)).config.providers[provider]
        assert cache.list_models(provider, entry, None) == ["vendor/m"]
        count = len(calls)
        yield path
        assert len(calls) == count
