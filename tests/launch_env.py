# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Mark the test process as a child: write a launch file and point `AGENT6_LAUNCH` at it."""

from __future__ import annotations

import contextlib
import dataclasses
import http.server
import json
import pathlib
import threading
from collections.abc import Callable, Generator, Sequence
from typing import Any, override

import pytest

from agent6 import kinds, paths
from agent6.app import stamps
from agent6.app.parallel import launch as child_launch
from agent6.sessions import child_dispatch, layout, manifest

FINISH: tuple[str, dict[str, Any]] = ("finish_session", {"summary": "Local child completed."})

# One turn's answer: a tool call, several in order, the turn's text, or an HTTP error's status.
type Answer = tuple[str, dict[str, Any]] | Sequence[tuple[str, dict[str, Any]]] | str | int


@dataclasses.dataclass(frozen=True, slots=True)
class Reasoned:
    """One turn's reasoning and the answer after it.

    Attributes:
        reasoning: The reasoning; a streamed reply sends it in a delta before the answer's.
        answer: The turn's answer.
    """

    reasoning: str
    answer: Answer


type Reply = Answer | Reasoned


@contextlib.contextmanager
def scripted_provider(
    replies: Sequence[tuple[str, dict[str, Any]] | str] = (FINISH,),
    *,
    cost_usd: float | None = None,
    usage: dict[str, Any] | None = None,
    before_reply: Callable[[dict[str, Any]], None] | None = None,
    reply_for: Callable[[dict[str, Any]], Reply] | None = None,
) -> Generator[tuple[str, list[dict[str, Any]]]]:
    """Serve an OpenAI-shaped endpoint that answers each call with the next scripted reply.

    The last reply repeats once the script runs out. Every request body is kept so a test can
    read what the child sent.

    Args:
        replies: `(tool name, arguments)` or an answer's text per call, in order.
        cost_usd: The reported cost per response; None exercises fallback-token accounting.
        usage: Wire token counts; None uses one input and one output token.
        before_reply: An optional barrier after recording the request and before answering.
        reply_for: Answers a request from its body instead of the script, so one endpoint
            serves a parent and its children; it may return several tool calls for one turn.

    Yields:
        The endpoint's `base_url` and the recorded request bodies.
    """
    calls: list[dict[str, Any]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"object":"list","data":[]}')

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            if before_reply is not None:
                before_reply(body)
            turn: Reply = (
                reply_for(body)
                if reply_for is not None
                else replies[min(len(calls) - 1, len(replies) - 1)]
            )
            reasoned = turn if isinstance(turn, Reasoned) else Reasoned("", turn)
            reply = reasoned.answer
            if isinstance(reply, int):
                self.send_error(reply)
                return
            message: dict[str, Any] = {"role": "assistant", "content": reply}
            if not isinstance(reply, str):
                # One `(name, arguments)` pair is one call; a sequence of pairs is a turn's calls.
                asked = [reply] if isinstance(reply[0], str) else reply
                number = len(calls)
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "index": index,
                            "id": f"call-{number}-{index}" if index else f"call-{number}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for index, (name, args) in enumerate(asked)
                    ],
                }
            # A session's worker streams; a side call asks for the whole completion at once.
            streamed = bool(body.get("stream"))
            thought = {"reasoning": reasoned.reasoning} if reasoned.reasoning else {}
            self.send_response(200)
            self.send_header(
                "Content-Type", "text/event-stream" if streamed else "application/json"
            )
            self.end_headers()
            chunk: dict[str, Any] = {
                "id": f"local-{len(calls)}",
                "object": "chat.completion.chunk" if streamed else "chat.completion",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        **({"delta": message} if streamed else {"message": message | thought}),
                        "finish_reason": "stop" if isinstance(reply, str) else "tool_calls",
                    }
                ],
                "usage": dict(usage)
                if usage is not None
                else {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
            if cost_usd is not None:
                chunk["usage"]["cost"] = cost_usd
            sent = json.dumps(chunk)
            if streamed:
                first = [{"choices": [{"index": 0, "delta": thought}]}] if thought else []
                sent = "".join(f"data: {json.dumps(frame)}\n\n" for frame in (*first, chunk))
                sent += "data: [DONE]\n\n"
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(sent.encode())

        @override
        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def dispatched(
    session_dir: pathlib.Path, *, parent: str, parent_answers: bool, number: int = 1
) -> None:
    """Record a written session as another's child, as its parent's dispatch leaves it.

    The manifest places the child; the launch file and the running dispatch record are the
    parent's.

    Args:
        session_dir: The child's session dir.
        parent: The parent's session id.
        parent_answers: Whether the parent's model answers the child's questions.
        number: The child's number in its group.
    """
    state, group = layout.layout_of(session_dir).state_dir, f"{parent}-p1"
    stamps.write_manifest(
        session_dir / manifest.MANIFEST_NAME,
        manifest.SessionManifest(
            session_id=session_dir.name,
            mode="run",
            user_task=f"task of {session_dir.name}",
            parallel=manifest.ParallelLineage(group=group, number=number, parent=parent),
        ),
    )
    private = layout.launch_dir(state, group)
    child_launch.write(
        private,
        child_launch.ChildLaunch(
            worktree=private / f"child-{number}",
            record_state=state,
            session_id=session_dir.name,
            task=f"task of {session_dir.name}",
            task_source="model",
            standing_dir=session_dir.with_name(parent),
            config=private / f"child-{number}-config.toml",
            settings=kinds.ModelSettings(kinds.ModelRoute("p", "base")),
            driver_role="worker",
            parent=parent,
            group=group,
            number=number,
            parent_answers=parent_answers,
        ),
    )
    child = child_dispatch.ChildRecord(
        session_id=session_dir.name,
        number=number,
        task=f"task of {session_dir.name}",
        submitted=True,
        reported=True,
    )
    record = child_dispatch.DispatchRecord(
        identity=group,
        source="model",
        owner="exec-1",
        turn=1,
        base="a" * 40,
        spec="",
        children=(child,),
        state="running",
    )
    child_dispatch.write_record(session_dir.with_name(parent), record, now=0.0)


def mark_child(
    monkeypatch: pytest.MonkeyPatch,
    where: pathlib.Path,
    *,
    settings: kinds.ModelSettings | None = None,
    driver_role: str = "worker",
    config: pathlib.Path | None = None,
    parent: str = "co",
    group: str = "fan",
    number: int = 1,
    gate_source: manifest.GateSource = "",
    operator_task: str | None = None,
    record_state: pathlib.Path | None = None,
    checkout: pathlib.Path | None = None,
    preset: str = "",
) -> pathlib.Path:
    """Write a child launch file under `where` and set `AGENT6_LAUNCH` and `AGENT6_CHILD`.

    Args:
        monkeypatch: The test's monkeypatch.
        where: A directory for the launch file.
        settings: The selected driver.
        driver_role: The role that names those settings.
        config: The snapshot the launch names; a placeholder path when the test loads none.
        parent: The parent session id.
        group: The group id.
        number: The child number.
        gate_source: The gate's origin.
        operator_task: The operator's task before composition.
        record_state: Where the child's record goes; the child's own state when None.
        checkout: The checkout to bind for tests that start the child.
        preset: The preset the parent ran with; "" writes a launch without one.

    Returns:
        The launch file's path.
    """
    path = child_launch.write(
        where,
        child_launch.ChildLaunch(
            preset=preset,
            worktree=checkout or where / f"child-{number}",
            clone=child_launch.CloneReceipt.capture(checkout) if checkout is not None else None,
            record_state=record_state or paths.state_dir(where / f"child-{number}"),
            session_id=f"{group}-l{number}",
            task="task",
            standing_dir=None,
            config=config if config is not None else where / f"child-{number}-config.toml",
            settings=settings or kinds.ModelSettings(kinds.ModelRoute("p", "base")),
            driver_role=driver_role,
            parent=parent,
            group=group,
            number=number,
            gate_source=gate_source,
            operator_task=operator_task,
        ),
    )
    monkeypatch.setenv(child_launch.ENV, str(path))
    monkeypatch.setenv("AGENT6_CHILD", "1")
    return path
