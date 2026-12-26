from __future__ import annotations

import json
import os
import pathlib
import signal
import tempfile
import time
from collections.abc import Callable

import pytest

from agent6 import kinds, paths
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.sandbox import jail_session
from agent6.sessions import event_log, layout
from agent6.sessions import shells as session_shells
from agent6.tools import background, command_tools, dispatch
from tests import jail_cases


def test_running_commands_excludes_an_exited_command(tmp_path: pathlib.Path) -> None:
    """An exited command stays on the roster but drops out of the queue count."""
    tools = dispatch.ToolDispatcher(
        root=tmp_path, config=config_model.Config(), session_dir=tmp_path / "session"
    )

    def policy(argv: tuple[str, ...], rw: tuple[pathlib.Path, ...]) -> kinds.JailPolicy:
        return kinds.JailPolicy(cwd=tmp_path, argv=argv, isolation="none", extra_rw_paths=rw)

    try:
        shells = tools.tool_context().get_background()
        live = shells.start(("/bin/sleep", "60"), policy)
        short = shells.start(("/bin/sh", "-c", "exit 0"), policy)
        ended, _ = shells.read(short.id, tail_lines=1, wait_s=5)
        assert ended.state == "exited"
        assert tools.running_commands() == 1
        shells.stop(live.id)
        assert tools.running_commands() == 0
    finally:
        tools.close()


def test_each_background_commands_end_is_journaled_once(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """The journal had no record of a job's end, so a failed background test run left no error.

    Every look at a job (`settle`, `read`, `roster`, `stop_all`) can be the first to see its end.
    """
    logs = tmp_path / "session" / "logs.jsonl"
    tools = build_dispatcher(
        root=tmp_path,
        config=config_model.Config.model_validate({"sandbox": {"run_commands": "allow"}}),
        session_dir=logs.parent,
        events=event_log.EventSink(logs),
    )
    shells = tools.tool_context().get_background()

    def start(script: str) -> str:
        argv = ["/bin/sh", "-c", script]
        return tools.dispatch("run_command", {"argv": argv, "background": True}).to_wire()[
            "background_id"
        ]

    def end_unseen(shell_id: str) -> None:
        # The launcher's answer, not a look: only a look at the job records its end.
        job = shells._get(shell_id).job
        deadline = time.monotonic() + 15
        while job.status().running:
            assert time.monotonic() < deadline, "the command never ended"
            time.sleep(0.01)

    def release() -> bool:
        (tmp_path / "release").touch()  # polled only once the wait has seen the command run
        return False

    failed = start("while [ ! -f release ]; do sleep 0.01; done; exit 1")
    shells.read(failed, tail_lines=1, wait_s=15, interrupted=release)
    passed = start("exit 0")
    end_unseen(passed)
    tools.settle_background()
    stopped = start("sleep 300")
    tools.dispatch("stop_background", {"id": stopped})
    left, unseen = start("sleep 300"), start("exit 3")
    end_unseen(unseen)
    tools.close()
    closed = logs.read_text(encoding="utf-8")
    tools.settle_background()
    shells.roster()
    shells.read(failed, tail_lines=1)
    shells.stop_all()
    assert logs.read_text(encoding="utf-8") == closed

    rows = [json.loads(line) for line in closed.splitlines()]
    ends = [event_log.payload(row) for row in rows if row["type"] == "command.ended"]
    watched = {end["background_id"]: end.pop("duration_s") is not None for end in ends}
    assert ends == [
        {"background_id": failed, "state": "exited", "exit_code": 1, "detail": ""},
        {"background_id": passed, "state": "exited", "exit_code": 0, "detail": ""},
        {"background_id": stopped, "state": "stopped", "exit_code": 137, "detail": ""},
        {"background_id": left, "state": "stopped", "exit_code": 137, "detail": ""},
        {"background_id": unseen, "state": "exited", "exit_code": 3, "detail": ""},
    ]
    assert watched == {failed: True, passed: False, stopped: True, left: True, unseen: False}
    order = [(row["type"], row.get("background_id")) for row in rows]
    for shell_id in watched:
        assert order.index(("tool.result", shell_id)) < order.index(("command.ended", shell_id))


@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
def test_loss_after_confirmed_stop_preserves_exit_and_records_missing_output(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """Teardown persists a lost final copy even when stop and exit are already cached."""
    work = tmp_path / "work"
    work.mkdir()
    session = jail_session.JailSession.open(
        kinds.JailPolicy(cwd=work, argv=(), isolation=isolation)
    )
    shells = background.BackgroundShells(tmp_path / "state")
    try:
        view = shells.start(
            (
                "/bin/sh",
                "-c",
                "printf 'before\\n'; while [ ! -f release ]; do sleep 0.01; done; "
                "printf 'unread\\n'",
            ),
            lambda a, rw: kinds.JailPolicy(cwd=work, argv=a, isolation=isolation),
            session=session,
        )
        deadline = time.monotonic() + 5
        while "before" not in shells.read(view.id, tail_lines=10)[1]:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        shell = shells._get(view.id)
        handle = shell.job._handle
        (work / "release").touch()
        while session.status_background(handle).running:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        real_read = jail_session.JailSession.read_background

        def lose(
            self: jail_session.JailSession, handle: str, *, offset: int, limit: int
        ) -> jail_session.BackgroundRead:
            assert shell.job._stopped
            assert shell.job.status().returncode == 0
            self._proc.kill()
            self._proc.wait(timeout=5)
            return real_read(self, handle, offset=offset, limit=limit)

        with monkeypatch.context() as patch:
            patch.setattr(jail_session.JailSession, "read_background", lose)
            shells.stop_all()
        record = json.loads((shell.dir / "result.json").read_text())
        assert record["returncode"] == 0 and record["error"] == ""
        assert "jail session protocol failed" in record["capture_error"]
        live = shells.roster()[0]
        assert live.returncode == 0 and live.detail == record["capture_error"]
        assert (shells.log_root / view.id / "out.log").read_bytes() == b"before\n"
        assert shell.job.stop() == ""
        shells.stop_all()
        assert json.loads((shell.dir / "result.json").read_text()) == record
        replay = session_shells.roster_from_dir(tmp_path / "state")
        assert "exited 0" in replay[0] and record["capture_error"] in replay[0]
    finally:
        shells.stop_all()
        session.close()


@pytest.mark.parametrize("isolation", ["none", "partial"])
@jail_cases.needs_procfs
def test_job_supervisor_loss_marks_capture_incomplete_after_observed_exit(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A retained exit code cannot hide loss of the job's capture worker."""
    session = jail_session.JailSession.open(
        kinds.JailPolicy(cwd=tmp_path, argv=(), isolation=isolation)
    )
    shells = background.BackgroundShells(tmp_path / "state")
    try:
        command = (
            "import os, pathlib, time\n"
            "pathlib.Path('worker').write_text(str(os.getppid()))\n"
            "print('before', flush=True)\n"
            "if os.fork(): os._exit(0)\n"
            "while not pathlib.Path('release').exists(): time.sleep(0.01)\n"
            "print('unread', flush=True)\n"
            "time.sleep(30)\n"
        )
        view = shells.start(
            ("/usr/bin/python3", "-c", command),
            lambda a, rw: kinds.JailPolicy(cwd=tmp_path, argv=a, isolation=isolation),
            session=session,
        )
        deadline = time.monotonic() + 5
        while True:
            view, text = shells.read(view.id, tail_lines=10)
            if view.returncode == 0 and "before" in text:
                break
            assert time.monotonic() < deadline
            time.sleep(0.01)
        worker = int((tmp_path / "worker").read_text())
        assert f"PPid:\t{session._proc.pid}\n" in pathlib.Path(f"/proc/{worker}/status").read_text()
        os.kill(worker, signal.SIGKILL)
        view, text = shells.read(view.id, tail_lines=10)
        assert view.returncode == 0 and "before" in text
        assert "output incomplete" in text and "job outcome or cleanup unknown" in view.detail
        record = json.loads((tmp_path / "state" / view.id / "result.json").read_text())
        assert "job outcome or cleanup unknown" in record["capture_error"]
    finally:
        shells.stop_all()
        session.close()


@pytest.mark.parametrize("isolation", [jail_cases.PARTIAL, jail_cases.FULL])
def test_dispatcher_adoption_does_not_grant_host_records(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """Confined commands can use the workspace but cannot read or overwrite adopted records."""
    work = tmp_path / "work"
    work.mkdir()
    control = work / "control"
    control.write_text("workspace")
    base = tmp_path
    if isolation == "partial" and base.resolve().is_relative_to(pathlib.Path("/tmp").resolve()):
        # Partial grants host /tmp but not host shared memory.
        base = pathlib.Path("/dev/shm")
        if not base.is_dir() or not os.access(base, os.W_OK):
            pytest.skip("partial records need --basetemp outside /tmp or writable /dev/shm")
    with tempfile.TemporaryDirectory(dir=base, prefix="agent6-capture-records-") as state:
        monkeypatch.setenv("XDG_STATE_HOME", state)
        session_dir = layout.SessionLayout(paths.state_dir(work), "s1").session_dir
        cfg = config_model.Config.model_validate(
            {"sandbox": {"run_commands": "allow"}, "harness": {"command_checkin_s": 0.5}}
        )
        access = session_runtime.prepare_local_execution(cfg, work, isolation)
        tools = dispatch.ToolDispatcher(
            root=work,
            config=cfg,
            isolation=isolation,
            session_dir=session_dir,
            command_access=access,
        )
        try:
            command = "while [ ! -f release ]; do sleep 0.01; done; echo adopted"
            started = tools.dispatch("run_command", {"argv": ["/bin/sh", "-c", command]}).to_wire()
            assert started["background_id"] == "bg1" and started["still_running"]
            (work / "release").touch()
            view, _ = tools.tool_context().get_background().read("bg1", tail_lines=1, wait_s=5)
            assert view.returncode == 0
            root = session_dir / session_shells.SHELLS_DIR
            records = [root / "logs/bg1/out.log", root / "bg1/meta.json", root / "bg1/result.json"]
            saved = [p.read_bytes() for p in records]
            assert b"adopted" in saved[0]
            probe = (
                "import json, sys; answers=[]\n"
                "for path in sys.argv[1:]:\n"
                " for mode in ('rb', 'ab'):\n"
                "  try:\n"
                "   with open(path, mode) as f:\n"
                "    f.read() if mode == 'rb' else f.write(b'intruder')\n"
                "   allowed=True\n"
                "  except OSError: allowed=False\n"
                "  answers.append(allowed)\n"
                "print(json.dumps(answers))\n"
            )
            result = command_tools.run_argv_in_jail(
                ("/usr/bin/python3", "-c", probe, str(control), *map(str, records)),
                access=access,
                label="run_command",
            )
            assert result.returncode == 0
            assert json.loads(result.stdout) == [
                True,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
            ]
            assert [p.read_bytes() for p in records] == saved
        finally:
            tools.close()


def test_request_ends_another_commands_wait_and_is_dropped_at_close(tmp_path: pathlib.Path) -> None:
    """A pending id ends read_background before its deadline but never survives teardown."""
    from agent6.sessions import ipc, process

    directory = tmp_path / "session"
    directory.mkdir()
    tools = dispatch.ToolDispatcher(
        root=tmp_path, config=config_model.Config(), session_dir=directory
    )
    process.write_worker_pid(directory, os.getpid(), tools.execution_id)

    def policy(argv: tuple[str, ...], rw: tuple[pathlib.Path, ...]) -> kinds.JailPolicy:
        return kinds.JailPolicy(cwd=tmp_path, argv=argv, isolation="none", extra_rw_paths=rw)

    try:
        ctx = tools.tool_context()
        roster = ctx.get_background()
        for _ in range(2):
            roster.start(("/bin/sleep", "60"), policy)
        assert ipc.request_background_stop(directory, "bg1")
        start = time.monotonic()
        result = command_tools.read_background(ctx, {"id": "bg2", "wait_s": 5})
        assert result.running and time.monotonic() - start < 4
        assert ipc.read_background_stops(directory) == {"bg1"}
    finally:
        tools.close()
    assert not (directory / "background-stop.request").exists()
    process.write_worker_pid(directory, os.getpid())
    assert not ipc.read_background_stops(directory)
