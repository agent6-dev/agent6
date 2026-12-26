"""Exercise stop publication across worker and turn boundaries."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import pathlib
import signal
import threading
from collections.abc import Generator
from typing import Any

import pytest

from agent6 import portable
from agent6.app import execution_finish, stop
from agent6.app.parallel import relay
from agent6.sandbox import jail_sweep
from agent6.sessions import event_log, ipc, ipc_steer, journal, process
from agent6.ui.cli import child_agent, entry, session_prompt
from agent6.viewmodel import listing
from tests import launch_env
from tests.unit import test_ask_followup as ask_followup
from tests.unit import test_child_watch as child_watch
from tests.unit import test_parent_stop as parent_stop
from tests.unit import test_stop_reply as stop_reply
from tests.unit import test_stop_session as stop_session


@pytest.mark.parametrize("urgent", [False, True])
def test_resume_ignores_late_stop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, urgent: bool
) -> None:
    """An urgent steer could put the abort in the next execution's inbox."""
    directory = parent_stop.prepare(tmp_path, monkeypatch)
    marker = directory / ipc.STOP_REQUEST_FILE
    saved: list[bytes] = []

    def reply(_: dict[str, Any]) -> launch_env.Reply:
        assert stop.stop_session(directory, request_only=True).ok
        saved.append(marker.read_bytes())
        if urgent:
            assert ipc_steer.submit_steer(directory, "continue", now=True)
        return launch_env.FINISH

    assert stop_reply.run(directory, reply) == 130
    first = parent_stop._end(directory)
    original = process.write_worker_pid

    def late(*args: Any, **kwargs: Any) -> None:
        original(*args, **kwargs)
        if not urgent:
            marker.write_bytes(saved[0])

    monkeypatch.setattr(process, "write_worker_pid", late)
    assert stop_reply.run(directory, lambda _: launch_env.FINISH, resume=True) == 0
    assert first["execution_id"] == json.loads(saved[0])["execution"]
    assert parent_stop._end(directory)["execution_id"] != first["execution_id"]
    assert not ipc_steer.queued_steers(directory)


def test_abort_never_occupies_the_slot(tmp_path: pathlib.Path) -> None:
    """A stop must not displace an unread instruction or create an inbox."""
    process.write_worker_pid(tmp_path, os.getpid())
    assert ipc_steer.submit_steer(tmp_path, "hold")
    assert ipc_steer.submit_steer(tmp_path, " ABORT ")
    assert ipc_steer.take_steer_answer(tmp_path) == "hold"
    assert not ipc_steer.queued_steers(tmp_path)
    assert (request := ipc.read_stop_request(tmp_path)) and request.now


@pytest.mark.parametrize("failure", ["lock", "write", "now", "", "{}"])
def test_publication_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A failed publication could still stop the run through a steer."""
    directory = stop_session._live_run(tmp_path, "live")
    process.write_worker_pid(directory, os.getpid())
    target = directory / ipc.STOP_REQUEST_FILE
    if failure == "lock":
        monkeypatch.setattr(
            portable, "locked_file", lambda _path=target: contextlib.nullcontext(False)
        )
    elif failure == "write":
        original = portable.atomic_write

        def fail(path: pathlib.Path, *args: Any, **kwargs: Any) -> None:
            if path == target:
                raise OSError("no write")
            original(path, *args, **kwargs)

        monkeypatch.setattr(portable, "atomic_write", fail)
    else:
        target.write_text(failure)
    outcome = stop.stop_session(directory, request_only=True)
    assert not outcome.ok and outcome.how == "failed"
    assert not ipc_steer.steer_answer_written(directory) and not ipc_steer.steer_request_pending(
        directory
    )
    if failure in ("lock", "write"):
        assert not target.exists()
    else:
        assert target.read_text() == failure
        assert "stop.request" in outcome.message


_DAMAGED = pytest.mark.parametrize("damaged", ["now", "", "{}"], ids=["word", "empty", "object"])


def _damaged_text(directory: pathlib.Path) -> str:
    """Return what a surface prints for the session's damaged stop record."""
    with pytest.raises(ipc.DamagedStopError) as damaged:
        ipc.read_stop_request(directory)
    assert str(damaged.value).startswith(f"{directory / ipc.STOP_REQUEST_FILE}: ")
    return f"ERROR: {damaged.value}\nRemove the file, then resume.\n"


@_DAMAGED
def test_resume_refuses_a_damaged_stop_request_and_names_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    damaged: str,
) -> None:
    """`agent6 resume` started the execution, which ended as `unexpected StopError`."""
    with launch_env.scripted_provider(["One."]) as (url, calls):
        asks = ask_followup._prepare(tmp_path, monkeypatch, url)
        assert entry.cli_main(["ask", "--session-id", "kept", "What does notes.txt say?"]) == 0
        target = asks / "kept" / ipc.STOP_REQUEST_FILE
        target.write_text(damaged)
        journal_before = (asks / "kept" / "logs.jsonl").read_bytes()
        capsys.readouterr()

        assert entry.cli_main(["resume", "kept", "--steer", "How long is it?"]) == 2
        told = capsys.readouterr()
        assert told.err.endswith(_damaged_text(asks / "kept"))
        assert "unexpected" not in told.out + told.err
        # Nothing started and nothing was removed: the session resumes once the file is gone.
        assert target.read_text() == damaged and len(calls) == 1
        assert (asks / "kept" / "logs.jsonl").read_bytes() == journal_before
        target.unlink()
        assert entry.cli_main(["resume", "kept", "--steer", "How long is it?"]) == 0


@_DAMAGED
def test_a_wait_for_a_front_ends_steer_fails_on_a_damaged_stop_request_by_name(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], damaged: str
) -> None:
    """A run waiting on its front-end's steer ended as `unexpected StopError ... report it`."""
    process.write_worker_pid(tmp_path, os.getpid(), execution="e1")
    process.register_frontend(tmp_path, os.getpid())
    (tmp_path / ipc.STOP_REQUEST_FILE).write_text(damaged)

    def wait() -> int:
        return 0 if ipc_steer.read_steer_answer(tmp_path) is None else 13

    assert entry.run_guarded(wait) == 1
    assert capsys.readouterr().err == _damaged_text(tmp_path)
    assert (tmp_path / ipc.STOP_REQUEST_FILE).read_text() == damaged


@_DAMAGED
def test_the_relay_of_a_childs_prompt_ends_on_a_damaged_stop_request_by_name(
    tmp_path: pathlib.Path, damaged: str
) -> None:
    """A child whose stop cannot be read puts no prompt before the operator."""
    parent = child_watch._Parent(tmp_path)
    child = child_watch._child(tmp_path, child_watch._prompt())
    process.write_worker_pid(child, os.getpid(), execution="e1")
    request = child / ipc.STOP_REQUEST_FILE
    request.write_text(damaged)
    before = {p: p.read_bytes() for p in child.rglob("*") if p.is_file()}

    with pytest.raises(ipc.DamagedStopError) as ended:
        relay.ChildWatch(parent.prompts, parent.dir)(child, "child", "waiting")
    assert str(ended.value).startswith(f"{request}: ")
    assert parent.asked == [] and parent.rows == []
    # No answer is written for the child, and the damaged record is as it was.
    assert {p: p.read_bytes() for p in child.rglob("*") if p.is_file()} == before

    def free() -> bool:
        """Return whether another thread can put a prompt before the operator."""
        taken = parent.prompts.one_at_a_time.acquire(blocking=False)
        if taken:
            parent.prompts.one_at_a_time.release()
        return taken

    with concurrent.futures.ThreadPoolExecutor(1) as other:
        assert other.submit(free).result()


@pytest.mark.parametrize("replace_child", [False, True])
def test_worker_changes_before_lock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, replace_child: bool
) -> None:
    """A delayed writer must not replace a resumed worker's own stop."""
    parent = stop_session._live_run(tmp_path, "parent")
    process.write_worker_pid(parent, os.getpid())
    child = stop_session._live_child(tmp_path, "child", parent.name)
    target = child if replace_child else parent
    monkeypatch.setattr(stop, "CHILDREN_WAIT_S", 0)
    original = portable.locked_file
    replaced = False

    @contextlib.contextmanager
    def resume(path: pathlib.Path) -> Generator[bool]:
        nonlocal replaced
        if not replaced and path == parent / ipc.STOP_REQUEST_FILE:
            replaced = True
            process.write_worker_pid(target, os.getpid())
            assert stop.stop_session(target, after_turn=True).ok
        with original(path) as held:
            yield held

    monkeypatch.setattr(portable, "locked_file", resume)
    outcome = stop.stop_session(parent, wait_s=0)
    assert replaced and (request := ipc.read_stop_request(target)) and not request.now
    if not replace_child:
        assert outcome.how == "stopped"


def test_racing_stops_keep_the_first_count(tmp_path: pathlib.Path) -> None:
    """Concurrent stops upgrade urgency without losing the count or changing execution."""
    process.write_worker_pid(tmp_path, os.getpid(), "first")
    reader = ipc.StopReader(tmp_path, "first")
    assert ipc.request_stop(tmp_path, execution="first", live_children=("child",))
    assert (initial := reader()) and not initial.now
    barrier = threading.Barrier(2)

    def publish(now: bool) -> None:
        barrier.wait(timeout=5)
        assert ipc.request_stop(tmp_path, execution="first", now=now, live_children=())

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(publish, (False, True)))
    request = reader()
    assert request and request.now and request.live_children == ("child",)
    process.write_worker_pid(tmp_path, os.getpid(), "second")
    assert ipc.request_stop(tmp_path, execution="second")
    assert ipc.request_stop(tmp_path, execution="first", now=True) is None
    assert reader() == request
    assert (saved := ipc.read_stop_request(tmp_path)) and saved.execution == "second"


def test_only_the_live_stop_is_listed(tmp_path: pathlib.Path) -> None:
    """A deferred stop stays on disk across a detach, without labelling the resume."""
    directory = stop_session._live_run(tmp_path, "live")
    process.write_worker_pid(directory, os.getpid())
    assert stop.stop_session(directory, after_turn=True).ok
    assert "stopping after this turn" in str(listing.summarize_session_dir(directory).detail)
    process.write_worker_pid(directory, os.getpid())
    assert "stopping after this turn" not in str(listing.summarize_session_dir(directory).detail)


def test_replacement_during_grace(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Escalation must check the worker record even when the old process is alive."""
    directory = stop_session._live_run(tmp_path, "live")
    process.write_worker_pid(directory, os.getppid())
    signals: list[int] = []

    def replace(_pid: int, sig: int) -> None:
        signals.append(sig)
        process.write_worker_pid(directory, os.getppid())

    monkeypatch.setattr(jail_sweep, "signal_group", replace)
    assert stop.stop_session(directory, wait_s=0, grace_s=0).ok
    assert signals == [signal.SIGTERM]


def test_shared_worker_never_signalled(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop aimed at one prompt must not kill the server."""
    directory = stop_session._live_run(tmp_path, "live")
    process.write_worker_pid(directory, os.getppid(), "first", shared=True)

    def fail(_pid: int, _sig: int) -> None:
        pytest.fail("shared worker")

    monkeypatch.setattr(jail_sweep, "signal_group", fail)
    assert stop.stop_session(directory, wait_s=0, grace_s=0).how == "requested"


def test_no_session_creation(tmp_path: pathlib.Path) -> None:
    """A delayed request must not recreate a removed directory."""
    directory = tmp_path / "gone"
    with pytest.raises(ipc.StopError):
        ipc.request_stop(directory, "ended")
    assert not directory.exists()


def test_end_during_publication(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An answer after final acceptance must not announce a pending stop."""
    directory = stop_session._live_run(tmp_path, "live")
    process.write_worker_pid(directory, os.getpid(), "first")
    publish = portable.atomic_write

    def accept(path: pathlib.Path, *args: Any, **kwargs: Any) -> None:
        if path == directory / ipc.STOP_REQUEST_FILE:
            process.clear_worker_pid(directory)
        publish(path, *args, **kwargs)

    monkeypatch.setattr(portable, "atomic_write", accept)
    assert stop.stop_session(directory, request_only=True).how == "stopped"
    assert ipc.read_stop_request(directory) == ipc.StopRequest(
        execution="first", now=True, live_children=()
    )


def test_deadline_after_end(tmp_path: pathlib.Path) -> None:
    """The backstop must not publish after the child records its end."""
    (tmp_path / "logs.jsonl").write_text(
        '{"type":"session.start","execution_id":"first","mode":"run"}\n'
        '{"type":"session.stop","execution_id":"first","reason":"finished"}\n'
    )
    ask, term = child_agent.arm_deadline(tmp_path, 0, "first", grace_s=60)
    try:
        ask.join(timeout=5)
        assert not ask.is_alive() and not ipc.read_stop_request(tmp_path)
    finally:
        term.cancel()
        term.join()


@pytest.mark.parametrize("own", [True, False])
def test_signal_cause(tmp_path: pathlib.Path, own: bool) -> None:
    """A signal could take its cause from the previous worker's request."""
    assert ipc.request_stop(tmp_path, "first", now=True, by="deadline")
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    execution_finish.journal_escape(
        events, KeyboardInterrupt(), execution_id="first" if own else "second", last_turn=1
    )
    assert parent_stop._end(tmp_path).get("stopped_by", "") == ("deadline" if own else "")
    assert ipc.read_stop_request(tmp_path)


def test_abort_at_park(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A parked worker used to take abort as an answer with no stop record."""
    directory = parent_stop.prepare(tmp_path, monkeypatch)
    emit = event_log.EventSink.emit

    def parked(sink: event_log.EventSink, event: journal.Event) -> None:
        emit(sink, event)
        if isinstance(event, journal.LoopParked):
            assert ipc_steer.submit_steer(directory, "abort")

    monkeypatch.setattr(
        session_prompt, "prompting_is_possible", lambda: not ipc.read_stop_request(directory)
    )
    monkeypatch.setattr(event_log.EventSink, "emit", parked)
    assert stop_reply.run(directory, lambda _: "", "--interactive") == 130
    end = parent_stop._end(directory)
    assert "operator stopped the parked run" in end["summary"]
    assert not ipc_steer.steer_answer_written(directory) and not ipc_steer.steer_request_pending(
        directory
    )
    assert ipc.read_stop_request(directory) == ipc.StopRequest(
        execution=end["execution_id"], now=True
    )
