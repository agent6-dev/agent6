# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Stop a child that waits for a free place, and read what its parent and the model hold of it.

The parent is a real loop or its dispatcher; its children are fakes that end when the test says.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import threading
import time
from collections.abc import Callable
from typing import Any
from unittest import mock

import pytest
from textual import widgets

from agent6 import child_records, kinds, paths
from agent6.harness import loop_conversation
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import panel as parallel_panel
from agent6.harness.parallel import work as child_work
from agent6.sessions import child_dispatch, ipc, layout, process
from agent6.ui import directive_actions
from agent6.ui.tui import app, dashboard, modals
from agent6.ui.web import server as web_server
from agent6.viewmodel import children, transcript_text
from tests import child_env
from tests.tui import waits
from tests.unit import test_children_background as background
from tests.web import signin, test_web_server

CAUSE = "cancelled by the operator"


def _session(tmp_path: pathlib.Path, name: str) -> tuple[pathlib.Path, pathlib.Path]:
    """Return a repository and the session dir a parent keeps its records in."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    run = layout.SessionLayout(paths.state_dir(repo), name)
    run.ensure()
    run.manifest_path.write_text(json.dumps({"version": 0, "session_id": name, "mode": "run"}))
    return repo, run.session_dir


def _line(
    tmp_path: pathlib.Path,
) -> tuple[parallel_dispatch.ParallelDispatcher, background._Children, pathlib.Path]:
    """Return a live parent's dispatcher with one place, its fake children and its session dir."""
    repo, directory = _session(tmp_path, "root")
    spawned = background._Children(repo, "root")
    dispatcher = background._dispatcher(repo, spawned)
    dispatcher.session_dir = directory
    dispatcher.max_children = 1
    process.write_worker_pid(directory, os.getpid(), dispatcher.execution_id)
    return dispatcher, spawned, directory


def _typed(directory: pathlib.Path, child: str) -> str:
    """Stop the child with `/stop ID` and return the reply."""
    ok, said = directive_actions.submit_composer_line(directory, f"/stop {child}")
    assert ok, said
    return said


def _terminal(directory: pathlib.Path, child: str) -> str:
    """Stop the child from its row in the run dashboard and return the notice."""
    said: list[str] = []

    async def scenario() -> None:
        tui = app.Agent6TUI(directory)
        async with tui.run_test(size=(140, 40)) as pilot:
            await pilot.press("ctrl+d")
            page = await waits.mounted(pilot, dashboard.DashboardScreen)
            table = page.query_one("#children", widgets.DataTable)
            table.focus()
            table.move_cursor(row=table.get_row_index(child))
            await pilot.pause()
            await pilot.press("x")
            await waits.mounted(pilot, modals.ConfirmModal)
            shown = str(tui.screen.query_one(widgets.Static).render())
            assert f"Stop child {child}?" in shown
            assert "Request an immediate stop for this child." in shown
            await pilot.press("left", "enter")
            await waits.wait_for(pilot, lambda: bool(tui._notifications), "the notice")
            said.extend(notice.message for notice in tui._notifications)

    asyncio.run(scenario())
    (only,) = said
    return only


def _web(directory: pathlib.Path, child: str) -> str:
    """Stop the child through the route its row's Stop… button posts to and return the message."""
    server = web_server.WebServer(("127.0.0.1", 0), pathlib.Path.cwd(), "", secret=signin.SECRET)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, data = test_web_server._post(
            server.server_address[1],
            f"/api/session/{directory.name}/stop_child",
            {"child": child},
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert status == 200, data
    return str(data["message"])


@pytest.mark.parametrize("surface", [_typed, _terminal, _web], ids=["typed", "terminal", "web"])
def test_a_queued_child_stops_and_its_parents_model_reads_why(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    surface: Callable[[pathlib.Path, str], str],
) -> None:
    """`/stop` said a queued child was not running, and neither row offered a stop for one."""
    repo, directory = _session(tmp_path, "run")
    monkeypatch.chdir(repo)
    spawned = background._Children(repo, "run")
    busy, waiting = "run-p1-l1", "run-p2-l1"
    said: list[str] = []
    read = background._calls(background.READ)
    provider = background._Script(
        (None, background._calls(("parallel", {"task": "busy"}), ("parallel", {"task": "waits"}))),
        (lambda: said.append(surface(directory, waiting)), read),
        (lambda: spawned.end(busy, path="a.txt"), read),
        (None, read),
    )
    harness = background._harness(repo, directory, provider, spawned, max_turns=4)
    harness.parallel.max_children = 1
    process.write_worker_pid(directory, os.getpid(), harness.execution_id)

    harness.run("start")

    assert said == [f"stop requested for queued child {waiting}"]
    told = f"child {waiting} ended without a result: never started: {CAUSE}"
    assert told not in provider.seen[1] and provider.seen[2].count(told) == 1
    never = [
        row
        for row in background._events(directory, "parallel.child_activity")
        if row["activity"] == "never_started"
    ]
    assert [(row["child"], row["detail"]) for row in never] == [(waiting, CAUSE)]
    assert (
        transcript_text.child_activity_body(never[0]) == f"child {waiting} never started: {CAUSE}"
    )
    # The stop reached that child alone: the running one finished and merged.
    assert list(spawned.results) == [busy] and not spawned.stopped
    assert (repo / "a.txt").exists()
    one, two = child_dispatch.read_records(directory)
    assert (one.state, two.state) == ("complete", "complete")
    end = two.children[0].end
    assert end is not None and end.words == f"never started: {CAUSE}"
    assert not (directory / ipc.BACKGROUND_STOP_REQUEST_FILE).exists()


def test_a_freed_place_passes_over_a_child_with_a_pending_stop(tmp_path: pathlib.Path) -> None:
    """A place that frees before the parent's next check must not start the stopped child."""
    dispatcher, spawned, directory = _line(tmp_path)
    busy, stopped, following = background._start(
        dispatcher, ("", "busy"), ("", "stop me"), ("", "next")
    ).children
    _typed(directory, stopped)
    spawned.end(busy)
    assert dispatcher.settle(loop_conversation.Conversation(), 2)
    assert list(spawned.results) == [busy, following]
    end = dispatcher.record("root-p2").child(stopped).end
    assert end is not None and end.words == f"never started: {CAUSE}"
    assert not ipc.read_background_stops(directory)


def test_a_child_that_starts_before_its_stop_is_read_stops_as_a_running_one(
    tmp_path: pathlib.Path,
) -> None:
    """The request lands after the parent looked for one and before it starts the child."""
    dispatcher, spawned, directory = _line(tmp_path)
    busy, waiting = background._start(dispatcher, ("", "busy"), ("", "waits")).children
    spawned.end(busy)
    read = ipc.read_background_stops
    said: list[str] = []
    looks: list[frozenset[str]] = []

    def read_too_early(session_dir: pathlib.Path) -> frozenset[str]:
        pending = read(session_dir)
        looks.append(pending)
        if len(looks) == 1:
            said.append(_typed(directory, waiting))
        return pending

    conversation = loop_conversation.Conversation()
    with mock.patch.object(ipc, "read_background_stops", read_too_early):
        dispatcher.settle(conversation, 2)
    assert said == [f"stop requested for queued child {waiting}"] and not looks[0]
    assert list(spawned.results) == [busy, waiting] and spawned.stopped == [waiting]
    dispatcher.settle(conversation, 3)
    assert not ipc.read_background_stops(directory)
    assert f"child {waiting} stopped by its parent, not merged" in str(conversation.to_wire())


def test_a_stop_before_the_worker_registers_reaches_the_started_child(
    tmp_path: pathlib.Path,
) -> None:
    """A child handed to the launcher has no worker of its own to take a stop."""
    from agent6.app import stop

    dispatcher, spawned, directory = _line(tmp_path)
    (starting,) = background._start(dispatcher, ("", "clones for a while")).children
    (row,) = children.children_of(directory)
    assert (row.status, row.launched) == ("starting", False)
    outcome = stop.stop_child(directory, starting)
    assert outcome is not None and (outcome.ok, outcome.message) == (
        True,
        f"{starting} stop requested",
    )
    dispatcher.settle(loop_conversation.Conversation(), 2)
    assert spawned.stopped == [starting] and not ipc.read_background_stops(directory)


def test_a_dispatch_with_one_queued_attempt_stopped_still_completes(tmp_path: pathlib.Path) -> None:
    dispatcher, spawned, directory = _line(tmp_path)
    finished, stopped = background._start(dispatcher, ("2", "work")).children
    _typed(directory, stopped)
    conversation = loop_conversation.Conversation()
    assert dispatcher.settle(conversation, 2) and list(dispatcher.open) == ["root-p1"]
    spawned.end(finished, path="a.txt")
    assert dispatcher.settle(conversation, 3) and not dispatcher.open
    record = dispatcher.record("root-p1")
    one, two = record.children
    assert record.state == "complete"
    assert one.merge is not None and one.merge.status == "merged"
    assert two.end is not None and two.end.words == f"never started: {CAUSE}"
    told = str(conversation.to_wire())
    assert told.count(f"child {stopped} ended without a result: never started: {CAUSE}") == 1
    assert f"{stopped}: FAILED -- never started: {CAUSE}; nothing merged." in told


@pytest.mark.parametrize("awaited", [None, "root-p1-l1", ""], ids=["boundary", "wait", "next"])
def test_a_stopped_continuation_leaves_the_earlier_result_and_tells_the_model_once(
    tmp_path: pathlib.Path, awaited: str | None
) -> None:
    """The restored record has no end to tell, so the model never read of the operator's stop."""
    dispatcher, spawned, directory = _line(tmp_path)
    events: list[Any] = []
    dispatcher.emit = events.append
    conversation = loop_conversation.Conversation()
    (sid,) = background._start(dispatcher, ("", "first")).children
    session = child_env.create_record(tmp_path / "repo", sid, parent="root")
    with (session / layout.LOGS_NAME).open("a", encoding="utf-8") as log:
        log.write('{"type":"session.stop","reason":"steer_abort"}\n')
    spawned.stop(sid)
    dispatcher.settle(conversation, 2)
    prior, (earlier,) = dispatcher.record("root-p1"), children.children_of(directory)
    (busy,) = background._start(dispatcher, ("", "busy")).children
    assert "queued" in child_work.steer(dispatcher, sid, "try again")
    assert children.children_of(directory)[0].status == "queued"

    assert _typed(directory, sid) == f"stop requested for queued child {sid}"
    if awaited is not None:
        # The request lands after the wait looked for one: the wait takes it, and a notice is due.
        started = time.monotonic()
        assert child_work.wait_for(dispatcher, awaited, 20, lambda: False)
        assert time.monotonic() - started < 10 and not ipc.read_background_stops(directory)
    assert dispatcher.settle(conversation, 3)
    spawned.end(busy)
    dispatcher.settle(conversation, 4)

    assert list(spawned.results) == [sid, busy] and spawned.stopped == [sid]
    assert dispatcher.record("root-p1").children == prior.children
    assert children.children_of(directory)[0] == earlier
    notice = (
        '<harness topic="parallel">'
        f"child {sid}: the operator cancelled its queued continuation; its earlier result stands."
        "</harness>"
    )
    assert json.dumps(conversation.to_wire()).count(json.dumps(notice)[1:-1]) == 1
    never = [e.model_dump() for e in events if getattr(e, "activity", "") == "never_started"]
    assert [transcript_text.child_activity_body(row) for row in never] == [
        f"child {sid} never started: {CAUSE}"
    ]


@pytest.mark.parametrize("awaited", ["", "run-p2-l1"], ids=["next", "queued"])
def test_a_parent_that_waits_on_its_children_takes_the_stop(
    tmp_path: pathlib.Path, awaited: str
) -> None:
    """The stop ends the wait, and the parent's next request says what became of the child."""
    repo, directory = _session(tmp_path, "run")
    spawned = background._Children(repo, "run")
    busy, waiting = "run-p1-l1", "run-p2-l1"
    said: list[str] = []
    running: list[str] = []

    def stop_soon() -> None:
        threading.Timer(0.3, lambda: said.append(_typed(directory, waiting))).start()

    provider = background._Script(
        (None, background._calls(("parallel", {"task": "busy"}), ("parallel", {"task": "waits"}))),
        (stop_soon, background._calls(("read_background", {"id": awaited, "wait_s": 60}))),
        (lambda: running.extend(spawned.running()), background._calls(background.READ)),
    )
    harness = background._harness(repo, directory, provider, spawned, max_turns=3)
    harness.parallel.max_children = 1
    process.write_worker_pid(directory, os.getpid(), harness.execution_id)
    started = time.monotonic()
    harness.run("start")
    assert time.monotonic() - started < 30, "the wait ended with the stop, not at its 60 seconds"
    assert said == [f"stop requested for queued child {waiting}"] and running == [busy]
    told = f"child {waiting} ended without a result: never started: {CAUSE}"
    assert provider.seen[2].count(told) == 1


def test_a_parent_that_takes_no_turn_takes_the_stop(tmp_path: pathlib.Path) -> None:
    """A run that opens with its children blocks on them, and no turn boundary reads the request."""
    dispatcher, spawned, directory = _line(tmp_path)
    first, second = background._start(dispatcher, ("2", "work")).children
    said: list[tuple[bool, str]] = []
    returned = threading.Event()

    def stop_then_finish() -> None:
        said.append(directive_actions.submit_composer_line(directory, f"/stop {second}"))
        while not returned.wait(0.05):
            for running in spawned.running():
                spawned.end(running)

    surface = threading.Timer(0.3, stop_then_finish)
    surface.start()
    dispatcher.wait()
    returned.set()
    surface.join()
    assert said == [(True, f"stop requested for queued child {second}")]
    assert list(spawned.results) == [first] and not ipc.read_background_stops(directory)


def test_a_queued_reviewer_stops_and_its_panel_reads_why(tmp_path: pathlib.Path) -> None:
    """A running reviewer takes `/stop ID`, so a queued one does; its panel completes without it."""
    dispatcher, spawned, directory = _line(tmp_path)
    dispatcher.authority = child_records.DispatchAuthority(panels=True)
    first, second = "root-rpanel-l1", "root-rpanel-l2"
    said: list[tuple[bool, str]] = []
    returned = threading.Event()

    def stop_then_finish() -> None:
        said.append(directive_actions.submit_composer_line(directory, f"/stop {second}"))
        # The panel blocks its caller: every reviewer that starts has to end.
        while not returned.wait(0.05):
            for running in spawned.running():
                spawned.end(running)

    contract = kinds.ConversationContract(system="s", opening="o", max_turns=2)
    surface = threading.Timer(0.3, stop_then_finish)
    surface.start()
    result = parallel_panel.dispatch_panel(
        dispatcher,
        [child_records.ChildTask("review", None, contract=contract) for _ in range(2)],
        panel_id="panel",
        at=spawned.base,
    )
    returned.set()
    surface.join()
    assert said == [(True, f"stop requested for queued child {second}")]
    assert list(spawned.results) == [first] and result.dispatched
    missing = result.children[1]
    assert missing is not None and missing.end is not None
    assert missing.end.words == f"never started: {CAUSE}"
