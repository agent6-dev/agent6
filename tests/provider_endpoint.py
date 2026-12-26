# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Serve a provider's replies over loopback and keep the requests received."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import http.server
import json
import threading
from collections.abc import Callable, Generator, Sequence
from typing import Any, override


@contextlib.contextmanager
def serve(
    reply: dict[str, Any] | list[dict[str, Any]] | str, *, status: int = 200
) -> Generator[tuple[str, list[dict[str, Any]]]]:
    """Serve one JSON object, a sequence of SSE data frames or a raw body on every request."""
    calls: list[dict[str, Any]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            calls.append({})
            self.answer()

        def do_POST(self) -> None:
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.answer()

        def answer(self) -> None:
            self.send_response(status)
            stream = isinstance(reply, list)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.end_headers()
            if isinstance(reply, str):
                body = reply
            elif stream:
                body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in reply)
            else:
                body = json.dumps(reply)
            self.wfile.write(body.encode())

        @override
        def log_message(self, format: str, *args: object) -> None:
            del format, args

    with _running(Handler) as url:
        yield url, calls


@contextlib.contextmanager
def _running(handler: type[http.server.BaseHTTPRequestHandler]) -> Generator[str]:
    """Run a loopback server and yield its `base_url`."""
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join()


BINDING_BETA = "thinking-binding-controls-2026-08-01"

# One reply of the Messages stand-in after its thinking: a tool call, the reply's text, or None for
# a reply that ends on the output cap with nothing but thinking, whose text the model omits.
type Answer = tuple[str, dict[str, Any]] | str | None


@dataclasses.dataclass(frozen=True, slots=True)
class Exchange:
    """One request that the Messages stand-in answered.

    Attributes:
        path: The request's path.
        headers: The request's headers, their names lowercased.
        body: The request's body.
        status: The reply's HTTP status.
        reply: The reply's body, as a reply that is not streamed has it.
    """

    path: str
    headers: dict[str, str]
    body: dict[str, Any]
    status: int
    reply: dict[str, Any]

    @property
    def betas(self) -> list[str]:
        """The values of the request's `anthropic-beta` header."""
        return self.headers.get("anthropic-beta", "").split(",")

    @property
    def binding(self) -> dict[str, Any] | None:
        """The request's `thinking.block_binding`, None without one."""
        return self.body.get("thinking", {}).get("block_binding")


def invalid_request(message: str) -> dict[str, Any]:
    """Return the body of an `invalid_request_error`."""
    return {"type": "error", "error": {"type": "invalid_request_error", "message": message}}


def bound_elsewhere(path: str, difference: str) -> dict[str, Any]:
    """Return the body of the API's refusal of a thinking block whose prefix changed.

    Args:
        path: The block's place in the request.
        difference: The refusal's last sentence.

    Returns:
        The error, in the API's words.
    """
    return invalid_request(
        f"{path}: Invalid `signature` in `thinking` block. The block is bound to a different"
        " conversation. Remove the block, or set"
        ' `thinking.block_binding.prefix_mismatch_behavior` to "drop_block". That setting requires'
        f" the `{BINDING_BETA}` value in the `anthropic-beta` header. {difference}"
    )


def _unmarked(value: Any) -> Any:
    """Return a request value without its `cache_control` marks."""
    if isinstance(value, dict):
        return {k: _unmarked(v) for k, v in value.items() if k != "cache_control"}
    return [_unmarked(item) for item in value] if isinstance(value, list) else value


def _signature(body: dict[str, Any], count: int) -> str:
    """Return the digests of `system`, `tools` and the first `count` messages of a request."""
    parts = (body.get("system"), body.get("tools"), body["messages"][:count])
    return ".".join(
        hashlib.sha256(json.dumps(_unmarked(part), sort_keys=True).encode()).hexdigest()
        for part in parts
    )


def _changed_prefixes(body: dict[str, Any]) -> list[tuple[str, str]]:
    """Return the place of each signed block whose prefix changed, and what changed."""
    found: list[tuple[str, str]] = []
    for i, message in enumerate(body["messages"]):
        if message["role"] != "assistant":
            continue
        for j, block in enumerate(message["content"]):
            if block["type"] != "thinking":
                continue
            made, now = block["signature"].split("."), _signature(body, i).split(".")
            system, tools, earlier = (a != b for a, b in zip(made, now, strict=True))
            if earlier:
                said = "A message before this block differs from when this block was created."
            elif system and tools:
                said = (
                    "The `system` prompt and the `tools` list both differ from when this block"
                    " was created."
                )
            elif system or tools:
                what = "`system` prompt" if system else "`tools` list"
                said = f"The {what} differs from the one this block was created with."
            else:
                continue
            found.append((f"messages.{i}.content.{j}", said))
    return found


def _frames(reply: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the stream events of a reply."""
    start: dict[str, Any] = {**reply, "content": [], "stop_reason": None}
    frames: list[dict[str, Any]] = [{"type": "message_start", "message": start}]
    for index, block in enumerate(reply["content"]):
        opened: dict[str, Any] = {**block}
        deltas: list[dict[str, Any]]
        if block["type"] == "thinking":
            opened |= {"thinking": "", "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": block["thinking"]},
                {"type": "signature_delta", "signature": block["signature"]},
            ]
        elif block["type"] == "text":
            opened["text"] = ""
            deltas = [{"type": "text_delta", "text": block["text"]}]
        else:
            opened["input"] = dict[str, Any]()
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
        frames.append({"type": "content_block_start", "index": index, "content_block": opened})
        frames += [{"type": "content_block_delta", "index": index, "delta": d} for d in deltas]
        frames.append({"type": "content_block_stop", "index": index})
    end = {"stop_reason": reply["stop_reason"]}
    frames.append({"type": "message_delta", "delta": end, "usage": reply["usage"]})
    return [*frames, {"type": "message_stop"}]


@contextlib.contextmanager
def messages(
    answer: Callable[[dict[str, Any]], Answer] = lambda _body: "Done.",
    *,
    models: Sequence[dict[str, Any]] = (),
    refuse: Callable[[dict[str, str], dict[str, Any]], tuple[int, dict[str, Any]] | None] = (
        lambda _headers, _body: None
    ),
) -> Generator[tuple[str, list[Exchange]]]:
    """Serve a Messages endpoint that checks the prefix of every signed thinking block.

    A test that passes against this stand-in proves nothing about the real API. It follows the
    vendor's documentation and the refusals seen live for a changed `tools` list, alone and with
    `system`. The sentences for `system` alone and for a changed message are made up.

    Every reply opens with a thinking block that is signed with digests of the request's `system`,
    `tools` and messages. A request that returns a block with another `system`, `tools` or earlier
    message gets a 400, or with `drop_block` one `thinking_dropped` entry for each such block. A
    `block_binding` without its beta is a 400 too.

    Args:
        answer: Returns what the model says to a request's body.
        models: The rows of `GET /models`.
        refuse: Returns a status and an error body for a request that never reaches the checks.

    Yields:
        The endpoint's `base_url` and the requests answered so far, in order.
    """
    sent: list[Exchange] = []

    def respond(headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if (refusal := refuse(headers, body)) is not None:
            return refusal
        binding = body.get("thinking", {}).get("block_binding")
        if binding is not None and BINDING_BETA not in headers.get("anthropic-beta", "").split(","):
            return 400, invalid_request("thinking.block_binding: Extra inputs are not permitted")
        changed = _changed_prefixes(body)
        if changed and (binding or {}).get("prefix_mismatch_behavior") != "drop_block":
            return 400, bound_elsewhere(*changed[0])
        said = answer(body)
        number = len(sent) + 1
        signature = _signature(body, len(body["messages"]))
        thinking = "" if said is None else f"Thought {number}."
        content: list[dict[str, Any]] = [
            {"type": "thinking", "thinking": thinking, "signature": signature}
        ]
        if said is None:
            stop = "max_tokens"
        elif isinstance(said, str):
            stop = "end_turn"
            content.append({"type": "text", "text": said})
        else:
            stop, (name, given) = "tool_use", said
            content.append(
                {"type": "tool_use", "id": f"toolu_{number}", "name": name, "input": given}
            )
        tokens = body["max_tokens"] if said is None else 1
        return 200, {
            "type": "message",
            "role": "assistant",
            "content": content,
            "stop_reason": stop,
            "usage": {"input_tokens": 1, "output_tokens": tokens},
            "input_transformations": [
                {"type": "thinking_dropped", "path": path, "reason": "prefix_binding_mismatch"}
                for path, _said in changed
            ],
        }

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            found = self.path.endswith("/models")
            self.write(200 if found else 404, {"data": list(models)} if found else {})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            headers = {name.lower(): value for name, value in self.headers.items()}
            status, reply = respond(headers, body)
            sent.append(Exchange(self.path, headers, body, status, reply))
            streamed = body.get("stream") or self.path.endswith(":streamRawPredict")
            self.write(status, reply, streamed=status == 200 and bool(streamed))

        def write(self, status: int, reply: dict[str, Any], *, streamed: bool = False) -> None:
            text = json.dumps(reply)
            if streamed:
                text = "".join(
                    f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n"
                    for frame in _frames(reply)
                )
            kind = "text/event-stream" if streamed else "application/json"
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.end_headers()
                self.wfile.write(text.encode())

        @override
        def log_message(self, format: str, *args: object) -> None:
            del format, args

    with _running(Handler) as url:
        yield url, sent
