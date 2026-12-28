from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable
from unittest import mock

import pytest

from agent6 import directive
from agent6.app import stop
from agent6.sessions import child_dispatch, id, ipc, ipc_steer, layout, process, shells
from agent6.tools import background, dispatch
from agent6.ui import directive_actions, directive_completion
from agent6.ui.cli import entry, steer_menu
from agent6.ui.web import actions
from tests import child_env, stop_env


def test_stop_recognizes_only_the_word_with_a_remainder() -> None:
    for text in ("/stop", "  /stop \n", "/stopping now", "mention /stop bg2"):
        assert directive.parse_stop(text) is None
    assert directive.parse_stop(" /STOP\tbg1 \n") == "bg1"
    assert directive.parse_stop("/stop bg1 bg2") == "bg1 bg2"


@pytest.mark.parametrize("surface", ["web", "pause", "script"])
def test_no_steer_for_a_mistyped_id(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    surface: str,
) -> None:
    """A mistyped id names no target and cannot become an instruction."""
    monkeypatch.chdir(tmp_path)
    run = stop_env.family(tmp_path)
    text = "/stop nonsense"
    refusal = stop_env.refusal("nonsense")
    if surface == "web":
        assert actions.steer(tmp_path, run.name, text) == (False, refusal)
    elif surface == "pause":
        lines = iter([text, "/continue"])
        assert steer_menu.pause_menu(run, input_fn=lambda _: next(lines)) == ""
        assert refusal in capsys.readouterr().out
    else:
        assert entry.main(["steer", run.name, text]) == 1
        assert refusal in capsys.readouterr().err
    assert not ipc_steer.steer_request_pending(run) and not ipc_steer.steer_answer_written(run)
    assert not ipc_steer.queued_steers(run) and not ipc.read_stop_request(run)


def test_every_offered_id_is_accepted_and_only_that_target_stops(tmp_path: pathlib.Path) -> None:
    run = stop_env.family(tmp_path)
    assert directive_completion.stoppable_ids(run) == stop_env.IDS
    with mock.patch.object(stop, "stop_session", wraps=stop.stop_session) as stopped:
        for typed in (*stop_env.IDS, "root-p2"):
            ok, said = directive_actions.submit_composer_line(run, f"/stop {typed}")
            assert ok, said
            if typed.startswith("bg"):
                assert said == (
                    f"stop requested for background command {typed}:"
                    " it stops when the model's current reply ends"
                )
                assert typed in ipc.read_background_stops(run)
            elif typed == stop_env.QUEUED:
                assert said == f"stop requested for queued child {typed}"
                assert typed in ipc.read_background_stops(run)
                stopped.assert_not_called()
            else:
                child = run.parent / (stop_env.IDS[1] if typed == "root-p2" else typed)
                stopped.assert_called_once_with(child, request_only=True)
                request = ipc.read_stop_request(child)
                assert request and request.now
                stopped.reset_mock()
    assert not ipc.read_stop_request(run) and not ipc_steer.steer_request_pending(run)


def _call(name: str, call_id: int, **args: object) -> dict[str, object]:
    return {"type": "tool.call", "name": name, "args_preview": args, "call_id": call_id}


_RETURNED = {"type": "tool.result", "name": "read_background", "ok": True, "call_id": 7}
_AT_ONCE = "at once, because the model is waiting on a background command"
_AFTER_REPLY = "when the model's current reply ends"


@pytest.mark.parametrize(
    ("events", "when"),
    [
        ([_call("read_background", 7, id="bg10")], _AT_ONCE),
        ([_call("read_background", 7, id="bg10"), _call("grep", 8) | {"panel_id": "p"}], _AT_ONCE),
        ([_call("read_background", 7, id="bg10"), _RETURNED], _AFTER_REPLY),
        ([_call("read_background", 7, id=stop_env.IDS[0])], _AFTER_REPLY),
        ([_call("run_command", 7, argv=["sleep", "60"])], _AFTER_REPLY),
        ([_call("read_background", 7, id="bg10"), {"type": "session.start"}], _AFTER_REPLY),
        ([], _AFTER_REPLY),
    ],
    ids=["waiting", "reviewer-call", "returned", "child", "foreground", "resumed", "replying"],
)
def test_the_answer_states_the_one_time_the_command_stops(
    tmp_path: pathlib.Path, events: list[dict[str, object]], when: str
) -> None:
    """The answer gave both times a command can stop at, whichever of the two applied."""
    run = stop_env.family(tmp_path)
    with (run / layout.LOGS_NAME).open("a", encoding="utf-8") as log:
        log.writelines(json.dumps(event) + "\n" for event in events)
    assert directive_actions.submit_composer_line(run, "/stop bg2") == (
        True,
        f"stop requested for background command bg2: it stops {when}",
    )


def test_no_stop_outside_the_live_roster(tmp_path: pathlib.Path) -> None:
    run = stop_env.family(tmp_path)
    for typed in ("root", "other", "root-p1-l2", "bg1", "bg3", "bg20", "bg2 bg10"):
        assert directive_actions.submit_composer_line(run, f"/stop {typed}") == (
            False,
            stop_env.refusal(typed),
        )
    with pytest.raises(id.SessionIdError, match="ambiguous") as error:
        id.resolve_session(layout.layout_of(run).state_dir, "root-p1-l")
    assert directive_actions.submit_composer_line(run, "/stop root-p1-l") == (
        False,
        str(error.value),
    )
    (run / process.WORKER_PID_FILE).unlink()
    for typed in ("bg2", stop_env.QUEUED):
        assert directive_actions.submit_composer_line(run, f"/stop {typed}") == (
            False,
            "nothing to stop: the session is not live",
        )
    # Nobody is left to start it: the record still says queued, and no surface shows it so.
    assert stop_env.QUEUED not in directive_completion.stoppable_ids(run)
    assert not ipc_steer.steer_request_pending(run)


def test_another_sessions_queued_child_is_refused(tmp_path: pathlib.Path) -> None:
    run = stop_env.family(tmp_path)
    other = run.parent / "other"
    stop_env.queue(other, "other-p1-l1")
    for typed in ("other-p1-l1", "other-p1"):
        assert directive_actions.submit_composer_line(run, f"/stop {typed}") == (
            False,
            stop_env.refusal(typed),
        )
    assert stop.stop_child(run, "other-p1-l1") is None
    assert not ipc.read_background_stops(run) and not ipc.read_background_stops(other)


def test_a_prefix_finds_a_queued_child_and_names_it_when_ambiguous(tmp_path: pathlib.Path) -> None:
    """A prefix is looked up among the session dirs, and a queued child often has none."""
    run = stop_env.family(tmp_path)
    assert directive_actions.submit_composer_line(run, "/stop root-p3") == (
        True,
        f"stop requested for queued child {stop_env.QUEUED}",
    )
    stop_env.queue(run, "root-p2-l2")
    assert directive_actions.submit_composer_line(run, "/stop root-p2") == (
        False,
        "run id 'root-p2' is ambiguous (2 matches): runs/root-p2-l1, runs/root-p2-l2",
    )
    assert ipc.read_background_stops(run) == {stop_env.QUEUED}


def test_a_pass_over_the_commands_keeps_a_queued_childs_stop(tmp_path: pathlib.Path) -> None:
    """The pass dropped every pending id, a child's before its parent could cancel it."""
    run = stop_env.family(tmp_path)
    for target in ("bg2", stop_env.QUEUED):
        assert directive_actions.submit_composer_line(run, f"/stop {target}")[0]
    tools = dispatch.ToolDispatcher(
        root=tmp_path, config=child_env.config(), isolation="none", session_dir=run
    )
    assert tools.stop_requested_commands() == ()
    assert ipc.read_background_stops(run) == {stop_env.QUEUED}


def test_an_unreadable_dispatch_record_hides_only_its_own_children(tmp_path: pathlib.Path) -> None:
    """One record another agent6 wrote must not take the other ids off offer."""
    run = stop_env.family(tmp_path)
    child_dispatch.record_path(run, "root-p4").write_text('{"version": 99}')
    assert directive_completion.stoppable_ids(run) == stop_env.IDS


def test_queued_ids_are_offered_in_dispatch_order(tmp_path: pathlib.Path) -> None:
    """A panel's id is random: sorted by id, its reviewers led the children queued before them."""
    run = stop_env.family(tmp_path)
    order = (("root-p4-l1", 2), ("root-p10-l1", 2), ("root-ra0-l1", 3), ("root-p11-l1", 4))
    for child, turn in sorted(order):
        stop_env.queue(run, child, turn=turn)
    children, commands = stop_env.IDS[:3], stop_env.IDS[3:]
    queued = tuple(child for child, _ in order)
    assert directive_completion.stoppable_ids(run) == (*children, *queued, *commands)


def test_a_grandchild_is_neither_offered_nor_stopped(tmp_path: pathlib.Path) -> None:
    """/stop offered and stopped any live descendant, a child's own child included."""
    run = stop_env.family(tmp_path)
    grandchild = run.parent / stop_env.GRANDCHILD
    assert process.read_live_worker_identity(grandchild) is not None
    assert stop_env.GRANDCHILD not in directive_completion.stoppable_ids(run)
    for typed in (stop_env.GRANDCHILD, "root-p1-l2-p"):
        assert directive_actions.submit_composer_line(run, f"/stop {typed}") == (
            False,
            stop_env.refusal(typed),
        )
    assert not ipc.read_stop_request(grandchild)


def test_background_requests_belong_to_one_execution(tmp_path: pathlib.Path) -> None:
    """Discard removes one request, a resume inherits none even after a crash."""
    run = stop_env.family(tmp_path)
    record = run / ipc.BACKGROUND_STOP_REQUEST_FILE
    for shell in ("bg2", "bg2", "bg10"):
        assert ipc.request_background_stop(run, shell)
    assert ipc.read_background_stops(run) == {"bg2", "bg10"}
    ipc.discard_background_stop(run, "bg2")
    assert ipc.read_background_stops(run) == {"bg10"}
    ipc.discard_background_stop(run, "bg10")
    assert not record.exists()
    assert ipc.request_background_stop(run, "bg10")
    process.write_worker_pid(run, os.getpid())
    assert not ipc.read_background_stops(run)
    (run / process.WORKER_PID_FILE).unlink()
    assert not ipc.request_background_stop(run, "bg2")


def test_a_dead_executions_commands_are_off_offer_before_the_next_builds_its_tools(
    tmp_path: pathlib.Path,
) -> None:
    """/stop offered a command a dead execution left, until the next one closed its record."""
    run = stop_env.family(tmp_path)
    for name, started_by in (("bg11", '"execution": "exec-0", '), ("bg12", "")):
        record = run / shells.SHELLS_DIR / name
        record.mkdir()
        (record / shells.META_NAME).write_text(f'{{{started_by}"command": "sleep 60"}}')
    # The next execution's tools close every one of them, whichever execution started it.
    assert shells.unfinished_ids(run / shells.SHELLS_DIR) == ("bg2", "bg10", "bg11", "bg12")
    assert directive_completion.stoppable_ids(run) == stop_env.IDS

    process.write_worker_pid(run, os.getpid(), "exec-2", shared=True)
    assert directive_completion.stoppable_ids(run) == stop_env.IDS[:3]
    for typed in ("bg2", "bg11", "bg12"):
        assert directive_actions.submit_composer_line(run, f"/stop {typed}") == (
            False,
            stop_env.refusal(typed),
        )
    assert not ipc.read_background_stops(run)


def test_a_background_command_records_the_execution_that_started_it(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """A start record did not say which execution started its command."""
    run = tmp_path / "run"
    run.mkdir()
    tools = build_dispatcher(root=tmp_path, config=child_env.config(), session_dir=run)
    started = tools.dispatch(
        "run_command", {"argv": ["sleep", "60"], "background": True}
    ).to_wire()["background_id"]
    meta = json.loads((run / shells.SHELLS_DIR / started / shells.META_NAME).read_text())
    assert meta["execution"] == tools.execution_id
    assert shells.unfinished_ids(run / shells.SHELLS_DIR, tools.execution_id) == (started,)
    assert shells.unfinished_ids(run / shells.SHELLS_DIR, "another") == ()


def test_a_new_execution_takes_an_earlier_executions_commands_off_offer(
    tmp_path: pathlib.Path,
) -> None:
    """A start record a crashed execution left stayed on offer, and /stop promised to stop it."""
    run = stop_env.family(tmp_path)
    background.BackgroundShells(run / shells.SHELLS_DIR)
    assert directive_completion.stoppable_ids(run) == stop_env.IDS[:3]
    for typed in stop_env.IDS[3:]:
        assert directive_actions.submit_composer_line(run, f"/stop {typed}") == (
            False,
            stop_env.refusal(typed),
        )
    assert not ipc.read_background_stops(run)
    unknown = "outcome unknown (no end recorded before the execution that started it ended)"
    assert shells.roster_from_dir(run / shells.SHELLS_DIR) == [
        "[bg1] exited 0: sleep 60",
        f"[bg2] {unknown}: sleep 60",
        f"[bg10] {unknown}: sleep 60",
    ]


def test_a_command_id_does_not_make_an_unrelated_session_a_child(tmp_path: pathlib.Path) -> None:
    """A prefix can resolve to another run named with --session-id bg2."""
    run = stop_env.family(tmp_path)
    other = run.parent / "bg2"
    (run.parent / "other").rename(other)
    assert id.resolve_session(layout.layout_of(run).state_dir, "bg").session_dir == other
    assert directive_actions.submit_composer_line(run, "/stop bg") == (
        False,
        stop_env.refusal("bg"),
    )
    assert not ipc.read_stop_request(other)


def test_background_never_queues_an_instruction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    session = stop_env.family(tmp_path)
    process.write_worker_pid(session, os.getpid(), "run")
    refused = (False, "No foreground command can move to the background.")
    assert directive_actions.submit_composer_line(session, "/background") == refused
    command = ipc.ForegroundCommand(execution="run", call_id=2)
    command.publish(session)
    assert actions.steer(tmp_path, session.name, " /BACKGROUND\tbg1") == (
        False,
        "/background takes no argument",
    )
    assert entry.main(["steer", session.name, "/background"]) == 0
    assert (
        capsys.readouterr().out.rstrip().endswith("Background requested for the running command.")
    )
    assert command.pending(session)
    assert directive_actions.submit_composer_line(session, "/background") == refused
    process.write_worker_pid(session, os.getpid(), "next")
    command.publish(session)
    assert directive_actions.submit_composer_line(session, "/background") == refused
    assert not ipc_steer.steer_request_pending(session) and not ipc_steer.queued_steers(session)
    assert not ipc.read_stop_request(session) and not ipc.read_background_stops(session)
