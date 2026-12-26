# SPDX-License-Identifier: Apache-2.0
"""Inspect the worker's HTTP requests across task boundaries."""

from __future__ import annotations

import base64
import dataclasses
import itertools
import json
import pathlib
from typing import Any
from unittest import mock

import httpx2
import pytest

from agent6 import operator_input
from agent6.harness.compaction import driver
from agent6.providers import anthropic, provider_types, transport
from agent6.sessions import ipc, ipc_steer
from agent6.ui import directive_actions
from tests import harness_env
from tests.unit import test_opening_task as opening
from tests.unit import test_operator_images as images
from tests.unit import test_task_start as start


def _requests(
    run: opening._Run,
    replies: list[provider_types.ProviderResponse],
    clear_after: tuple[int, ...] = (),
    task: str = opening._OPENING,
) -> list[str]:
    """Capture serialized requests before returning each scripted tool call."""
    bodies: list[str] = []
    directory = run.session.session_dir
    run.session.ensure()
    run.session.manifest_path.write_text('{"mode":"run"}')
    run.worker.bridge = dataclasses.replace(
        run.worker.bridge,
        take_clear=lambda: ipc.take_clear_request(directory),
        clear_requested=lambda: ipc.clear_requested(directory),
    )
    harness_env.rebuild(
        run.worker, provider=anthropic.AnthropicProvider("test", "claude-sonnet-5-5")
    )
    run.worker.max_turns = len(replies)

    def post(url: str, *, content: bytes, **kwargs: Any) -> httpx2.Response:
        reply = replies[len(bodies)]
        bodies.append(content.decode())
        if len(bodies) in clear_after:
            assert directive_actions.submit_composer_line(directory, "/clear")[0]
        return httpx2.Response(
            200,
            json={
                "content": reply.raw["content"],
                "stop_reason": reply.stop_reason,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    with mock.patch.object(transport, "http_post", post):
        run.worker.run(task)
    assert len(bodies) == len(replies)
    return bodies


@pytest.mark.parametrize("endpoint", [False, True])
@pytest.mark.parametrize("words", [False, True])
def test_clear_keeps_opening_images(tmp_path: pathlib.Path, endpoint: bool, words: bool) -> None:
    """A local clear kept the image label but discarded the image itself."""
    run = start._run(tmp_path)
    directory = run.session.session_dir
    ref = images.stored(directory)
    message = operator_input.OperatorInput(parts=("Inspect this", ref) if words else (ref,))
    ipc_steer.write_launch_input(directory, message)
    if endpoint:
        harness_env.rebuild(run.worker, compactor=driver.Endpoint())
    harness_env.rebuild(
        run.worker,
        compaction=dataclasses.replace(
            run.worker.parts.compaction,
            endpoint=provider_types.EndpointCompaction(endpoint, endpoint),
            keep_operator_messages=0,
        ),
    )
    bodies = _requests(run, [opening._read(n) for n in range(4)], (2, 3), message.text)
    assert len(run.events("compact.cleared")) == 2
    for body in bodies:
        blocks = [b for m in json.loads(body)["messages"] for b in m["content"]]
        assert sum(b.get("text", "").count(message.text) for b in blocks) == 1
        assert [base64.b64decode(b["source"]["data"]) for b in blocks if b["type"] == "image"] == [
            images.png()
        ]


@pytest.mark.parametrize("endpoint", [False, True])
@pytest.mark.parametrize("automatic", [False, True])
def test_clear_keeps_current_request(
    tmp_path: pathlib.Path, endpoint: bool, automatic: bool
) -> None:
    """A step belongs to its nearest operator request, even with no room for quotes."""
    run = start._run(tmp_path, "all" if automatic else "off")
    if endpoint:
        harness_env.rebuild(run.worker, compactor=driver.Endpoint())
    harness_env.rebuild(
        run.worker,
        compaction=dataclasses.replace(
            run.worker.parts.compaction,
            endpoint=provider_types.EndpointCompaction(endpoint, endpoint),
            keep_operator_messages=0 if automatic else -1,
        ),
    )
    queued = "Inspect " + "the very long line " * 40 + "here.\nKeep this last line intact."
    standing = "Check the parser for regressions"
    for command in (f"/task {queued}", f"/standing {standing}"):
        assert directive_actions.submit_composer_line(run.session.session_dir, command)[0]
    bodies = _requests(
        run,
        [
            opening._read(1),
            opening._read(2),
            start._add(4),
            opening._pass("0004"),
            opening._finish(5),
            start._add(5, "0002"),
            opening._pass("0005"),
            opening._pass("0002"),
            start._add(6, "0003"),
            opening._read(10),
        ],
        clear_after=(2, 3, 8) if automatic else (2, 3, 5, 6, 8, 9),
    )
    assert len(run.events("compact.cleared")) == 6
    for index, request in {
        2: opening._OPENING,
        3: opening._OPENING,
        5: queued,
        6: queued,
        8: standing,
        9: standing,
    }.items():
        text = "\n".join(
            block["text"]
            for message in json.loads(bodies[index])["messages"]
            for block in message["content"]
            if block["type"] == "text"
        )
        assert "The earlier history was left out without a summary." in text
        assert text.count(request) == 1
        if request != opening._OPENING:
            assert opening._OPENING not in bodies[index]


def test_queued_request_size(tmp_path: pathlib.Path) -> None:
    """Finished tasks must not accumulate in the first request for the next job."""
    sizes: dict[str, list[int]] = {}
    for policy in ("off", "queued"):
        path = tmp_path / policy
        path.mkdir()
        run = start._run(path, policy)
        tasks = [f"Inspect item {i:02}" for i in range(1, 51)]
        for task in tasks:
            assert directive_actions.submit_composer_line(run.session.session_dir, f"/task {task}")[
                0
            ]
        replies = [opening._read(1), opening._finish(2)]
        replies.extend(opening._pass(f"{i:04}") for i in range(2, 52))
        requests = _requests(run, replies)[2:]
        for i, (body, task) in enumerate(zip(requests, tasks, strict=True), start=2):
            assert f'<harness topic=\\"focus\\">Current task ({i:04}):</harness> {task}' in body
        sizes[policy] = list(map(len, requests))
    assert all(b > a for a, b in itertools.pairwise(sizes["off"]))
    # The first handover lists the queue. Only the turn counter grows after it (9 to 10).
    assert max(sizes["queued"][1:]) <= sizes["queued"][1] + 1
