"""The local command supervisor serves unconfined jobs on Linux and macOS."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from collections.abc import Iterator

import pytest

from agent6 import kinds
from agent6.sandbox import jail_session

_SLEEP = (sys.executable, "-c", "import time; time.sleep(30)")


@pytest.fixture
def session(tmp_path: pathlib.Path) -> Iterator[jail_session.JailSession]:
    owner = jail_session.JailSession.open(
        kinds.JailPolicy(cwd=tmp_path, argv=(), isolation="none", network="host")
    )
    try:
        yield owner
    finally:
        assert not owner.close()


def test_command_receives_literal_argv_and_workspace(
    session: jail_session.JailSession, tmp_path: pathlib.Path
) -> None:
    args = ["", "two words", "$HOME; *", "line\nbreak"]
    script = "import json, os, sys; print(json.dumps([os.getcwd(), sys.argv[1:]]))"
    result = session.run((sys.executable, "-c", script, *args))
    assert isinstance(result, kinds.CommandResult) and result.ok
    assert json.loads(result.stdout) == [str(tmp_path.resolve()), args]


def test_failed_exec_is_distinct_from_exit_127(
    session: jail_session.JailSession, tmp_path: pathlib.Path
) -> None:
    missing = session.run((str(tmp_path / "missing"),))
    assert isinstance(missing, kinds.CommandResult)
    assert missing.exec_failed and missing.returncode == 127 and missing.stderr
    exited = session.run((sys.executable, "-c", "raise SystemExit(127)"))
    assert isinstance(exited, kinds.CommandResult)
    assert not exited.exec_failed and exited.returncode == 127


def test_timeout_leaves_the_session_usable(session: jail_session.JailSession) -> None:
    result = session.run(_SLEEP, timeout_s=0.2)
    assert isinstance(result, kinds.CommandResult) and result.timed_out and result.returncode == 124
    after = session.run((sys.executable, "-c", "pass"))
    assert isinstance(after, kinds.CommandResult) and after.ok


def _exit(session: jail_session.JailSession, handle: str) -> int | None:
    deadline = time.monotonic() + 5
    while (status := session.status_background(handle)).running:
        assert time.monotonic() < deadline, status
        time.sleep(0.01)
    assert not status.error and not status.capture_error
    return status.returncode


def test_status_then_stop_retains_exit_and_raw_bytes(session: jail_session.JailSession) -> None:
    script = "import os; os.write(1, bytes(range(256))); raise SystemExit(23)"
    handle = session.start_background((sys.executable, "-c", script))
    assert _exit(session, handle) == 23
    stopped = session.stop_background(handle)
    assert stopped.returncode == 23 and not stopped.error and not stopped.capture_error
    assert session.stop_background(handle) == stopped
    capture = session.read_background(handle, offset=0)
    assert not capture.capture_error and capture.data == bytes(range(256))
    assert capture.next_offset == capture.size == 256


def test_eof_reaps_a_running_command(session: jail_session.JailSession) -> None:
    script = "import os, time; print(os.getpid(), flush=True); time.sleep(30)"
    handle = session.start_background((sys.executable, "-c", script))
    deadline = time.monotonic() + 5
    while not (data := session.read_background(handle, offset=0).data).endswith(b"\n"):
        assert time.monotonic() < deadline, data
        time.sleep(0.01)
    pid = int(data)
    os.kill(pid, 0)
    assert not session.close()
    assert session._proc.returncode == 0
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_stopping_one_job_leaves_its_sibling_running(
    session: jail_session.JailSession, tmp_path: pathlib.Path
) -> None:
    script = "import os, time\nwhile not os.path.exists('release'): time.sleep(.01)"
    sibling = session.start_background((sys.executable, "-c", script))
    other = session.start_background(_SLEEP)
    assert session.status_background(sibling).running
    stopped = session.stop_background(other)
    assert stopped.returncode == 137 and not stopped.error
    assert session.status_background(sibling).running
    (tmp_path / "release").touch()
    assert _exit(session, sibling) == 0
