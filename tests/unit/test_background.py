# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Unit regressions for background command lifecycle bookkeeping."""

from __future__ import annotations

import os
import pathlib
from collections.abc import Iterator
from typing import Any, cast, override

import pytest

from agent6 import kinds
from agent6.sandbox import jail_jobs, jail_session
from agent6.sessions import event_log, journal
from agent6.sessions import shells as session_shells
from agent6.tools import background, command_tools, schema


class _Job:
    def __init__(self, *, stop_error: str = "") -> None:
        self.stopped = False
        self.running = True
        self.stop_error = stop_error

    def status(self) -> jail_session.BackgroundStatus:
        return jail_session.BackgroundStatus(
            running=self.running, returncode=None if self.running else -9, error=""
        )

    def copy_output(self, log_fd: int) -> str:
        return ""

    def close(self) -> str:
        return ""

    def stop(self) -> str:
        self.stopped = True
        if not self.stop_error:
            self.running = False
        return self.stop_error


class _Session:
    def __init__(self, survivors: frozenset[int] = frozenset()) -> None:
        self.stopped: list[str] = []
        self.survivors = survivors

    def status_background(self, _handle: str) -> jail_session.BackgroundStatus:
        return jail_session.BackgroundStatus(running=True, returncode=None, error="")

    def read_background(
        self, handle: str, *, offset: int, limit: int
    ) -> jail_session.BackgroundRead:
        return jail_session.BackgroundRead(data=b"", next_offset=offset, size=offset)

    def stop_background(self, handle: str) -> jail_session.Stopped:
        self.stopped.append(handle)
        return jail_session.Stopped(returncode=-9, survivors=self.survivors)


def _fail_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    real_write = pathlib.Path.write_text

    def write_text(self: pathlib.Path, *args: Any, **kwargs: Any) -> int:
        if self.name == "meta.json":
            raise OSError("disk full")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "write_text", write_text)


def test_start_stops_a_command_when_its_metadata_cannot_be_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed roster write must not leave a started command unreachable."""
    job = _Job()

    def start_in_jail(*_args: object, **_kwargs: object) -> _Job:
        return job

    monkeypatch.setattr(jail_jobs, "start_in_jail", start_in_jail)
    _fail_metadata(monkeypatch)
    shells = background.BackgroundShells(tmp_path / "shells")

    with pytest.raises(background.BackgroundError, match="could not record"):
        shells.start(("sleep", "60"), lambda _a, _rw: cast(kinds.JailPolicy, object()))

    assert job.stopped
    assert shells.roster() == []


def test_a_command_is_still_reachable_when_registration_and_its_stop_fail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed cleanup must stay in memory so teardown can retry it."""
    job = _Job(stop_error="pid 42 survived SIGKILL")

    def start_in_jail(*_args: object, **_kwargs: object) -> _Job:
        return job

    monkeypatch.setattr(jail_jobs, "start_in_jail", start_in_jail)
    _fail_metadata(monkeypatch)
    shells = background.BackgroundShells(tmp_path / "shells")

    with pytest.raises(background.BackgroundError, match="cleanup failed"):
        shells.start(("sleep", "60"), lambda _a, _rw: cast(kinds.JailPolicy, object()))

    assert [view.state for view in shells.roster()] == ["stop failed"]
    job.stop_error = ""
    assert shells.stop("bg1").state == "stopped"


_GONE = jail_session.BackgroundStatus(running=False, returncode=None, error="")
_LOST = jail_session.BackgroundStatus(running=False, returncode=None, error="launcher lost")


@pytest.mark.parametrize(
    ("seen", "stop_error", "view", "end"),
    [
        (_GONE, "", "died", ("died", None, "")),
        (_LOST, "", "unknown", None),
        (None, "", "stopped", ("stopped", -9, "")),
        (None, "pid 42 survived", "stop failed", ("stopped", -9, "pid 42 survived")),
        (_GONE, "pid 42 survived", "stop failed", ("died", None, "pid 42 survived")),
    ],
    ids=["died", "launcher lost", "stopped", "stop failed", "stop failed after a death"],
)
def test_a_journaled_end_says_how_the_command_ended_not_how_its_cleanup_did(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: jail_session.BackgroundStatus | None,
    stop_error: str,
    view: str,
    end: tuple[str, int | None, str] | None,
) -> None:
    """`stop failed` describes the cleanup, and a lost launcher saw no end at all."""

    class Job(_Job):
        @override
        def status(self) -> jail_session.BackgroundStatus:
            return seen or super().status()

        @override
        def stop(self) -> str:
            super().stop()
            self.running = False
            return stop_error

    def start_in_jail(*_args: object, **_kwargs: object) -> _Job:
        return Job()

    monkeypatch.setattr(jail_jobs, "start_in_jail", start_in_jail)
    events: list[journal.Event] = []
    shells = background.BackgroundShells(tmp_path / "shells", events.append)
    shells.start(("sleep", "60"), lambda _a, _rw: cast(kinds.JailPolicy, object()))
    assert events == []  # an end seen here would precede the `tool.result` that names the job

    assert shells.stop("bg1").state == view
    shells.stop_all()
    rows = [event.model_dump(exclude_unset=True) for event in events]
    assert [(row["state"], row["exit_code"], row["detail"]) for row in rows] == (
        [end] if end else []
    )


def test_a_dead_journal_does_not_keep_a_job_or_its_log_open(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teardown stops and closes every job when it cannot journal the first one's end."""
    jobs: list[_Job] = []

    def start_in_jail(*_args: object, **_kwargs: object) -> _Job:
        jobs.append(_Job())
        return jobs[-1]

    def unwritable(_event: journal.Event) -> None:
        raise event_log.EventWriteError("event journal unwritable")

    monkeypatch.setattr(jail_jobs, "start_in_jail", start_in_jail)
    shells = background.BackgroundShells(tmp_path / "shells", unwritable)
    for _ in range(2):
        shells.start(("sleep", "60"), lambda _a, _rw: cast(kinds.JailPolicy, object()))
    log_fds = [shell.log_fd for shell in shells._shells.values()]

    shells.stop_all()

    assert [job.stopped for job in jobs] == [True, True]
    for log_fd in log_fds:
        with pytest.raises(OSError):
            os.fstat(log_fd)


def test_stop_all_closes_every_log_descriptor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run teardown releases the raw descriptors held for safe output reads."""
    job = _Job()

    def start_in_jail(*_args: object, **_kwargs: object) -> _Job:
        return job

    monkeypatch.setattr(jail_jobs, "start_in_jail", start_in_jail)
    shells = background.BackgroundShells(tmp_path / "shells")
    view = shells.start(("sleep", "60"), lambda _a, _rw: cast(kinds.JailPolicy, object()))
    log_fd = shells._get(view.id).log_fd
    os.fstat(log_fd)

    shells.stop_all()

    with pytest.raises(OSError):
        os.fstat(log_fd)
    assert shells.stop_all() == []


def test_read_background_output_is_scrubbed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Escape payloads drop before the line cap, so only command text counts as lines."""
    job = _Job()

    def start_in_jail(*_args: object, **_kwargs: object) -> _Job:
        return job

    monkeypatch.setattr(jail_jobs, "start_in_jail", start_in_jail)
    shells = background.BackgroundShells(tmp_path / "shells")
    view = shells.start(("sleep", "60"), lambda _a, _rw: cast(kinds.JailPolicy, object()))
    log = shells.log_root / view.id / "out.log"
    log.write_bytes(b"old\n\x1b[32mout\x1b[0m\n\x1b]0;hidden\npayload\x07")
    try:
        _view, output = shells.read(view.id, tail_lines=1)
        assert output == "... 1 earlier lines ...\nout"
        assert log.read_bytes() == b"old\n\x1b[32mout\x1b[0m\n\x1b]0;hidden\npayload\x07"
    finally:
        shells.stop_all()


def test_a_one_line_read_keeps_the_exit_and_not_the_shell_script(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _Job()

    def start_in_jail(*_args: object, **_kwargs: object) -> _Job:
        return job

    monkeypatch.setattr(jail_jobs, "start_in_jail", start_in_jail)
    shells = background.BackgroundShells(tmp_path / "shells")
    view = shells.start(
        ("sh", "-c", "cat <<EOF\nHEREDOC BODY\nEOF"),
        lambda _a, _rw: cast(kinds.JailPolicy, object()),
    )
    try:
        job.running = False
        out = command_tools.read_background_command(
            schema.ReadBackgroundInput(id=view.id, tail_lines=1),
            shells=shells,
            wait_s=0,
            interrupted=lambda: False,
        ).to_wire()
        line = out["command"]
        assert out["returncode"] == -9 and "sh -c" in line and "cat <<EOF" in line
        assert len(line.splitlines()) == 1 and "…" in line and "HEREDOC BODY" not in line
    finally:
        shells.stop_all()


def test_read_names_the_size_when_the_byte_cap_cuts_the_output(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capped result says how large the complete background output was."""
    job = _Job()

    def start_in_jail(*_args: object, **_kwargs: object) -> _Job:
        return job

    monkeypatch.setattr(jail_jobs, "start_in_jail", start_in_jail)
    shells = background.BackgroundShells(tmp_path / "shells")
    view = shells.start(("sleep", "60"), lambda _a, _rw: cast(kinds.JailPolicy, object()))
    log = tmp_path / "shells" / "logs" / view.id / "out.log"
    log.write_bytes(b"x" * (background._TAIL_BYTES + 1000))

    _view, output = shells.read(view.id, tail_lines=200)

    total = background._TAIL_BYTES + 1000
    assert f"{total} bytes total" in output


def test_read_drops_the_line_the_byte_cap_cut_through(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read drops the line the byte cap cut through; a cut on a line boundary keeps the line."""
    job = _Job()

    def start_in_jail(*_args: object, **_kwargs: object) -> _Job:
        return job

    monkeypatch.setattr(jail_jobs, "start_in_jail", start_in_jail)
    shells = background.BackgroundShells(tmp_path / "shells")
    view = shells.start(("sleep", "60"), lambda _a, _rw: cast(kinds.JailPolicy, object()))
    log = tmp_path / "shells" / "logs" / view.id / "out.log"
    cap = background._TAIL_BYTES

    log.write_bytes(b"a" * (cap + 100) + b"\nlast\n")
    _view, output = shells.read(view.id, tail_lines=200)
    assert output.splitlines()[1:] == ["last"]

    log.write_bytes(b"a" * 99 + b"\n" + b"b" * (cap - 1) + b"\n")
    _view, output = shells.read(view.id, tail_lines=200)
    assert output.splitlines()[1:] == ["b" * (cap - 1)]


@pytest.mark.parametrize("job_id", ["bg1", "bg-1"])
def test_the_result_reader_accepts_both_recorded_job_id_forms(
    tmp_path: pathlib.Path, job_id: str
) -> None:
    root = tmp_path / "shells"
    job = root / job_id
    job.mkdir(parents=True)
    (job / "result.json").write_text('{"returncode": 7}', encoding="utf-8")
    assert session_shells.result_record(root, job_id) == {"returncode": 7}


def test_the_disk_roster_skips_metadata_that_is_not_an_object(tmp_path: pathlib.Path) -> None:
    """One malformed shell record must not break every roster surface."""
    shell = tmp_path / "shells" / "bg1"
    shell.mkdir(parents=True)
    (shell / "meta.json").write_text("[]", encoding="utf-8")

    assert session_shells.roster_from_dir(tmp_path / "shells") == []


def test_the_disk_roster_tolerates_its_root_disappearing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent session cleanup between the existence check and listing is harmless."""
    root = tmp_path / "shells"
    root.mkdir()
    real_iterdir = pathlib.Path.iterdir

    def iterdir(self: pathlib.Path) -> Iterator[pathlib.Path]:
        if self == root:
            raise FileNotFoundError(root)
        return real_iterdir(self)

    monkeypatch.setattr(pathlib.Path, "iterdir", iterdir)

    assert session_shells.roster_from_dir(root) == []


def test_adopt_stops_a_command_when_its_metadata_cannot_be_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handed-back command is live before its roster write, like a fresh start."""
    session = _Session()
    _fail_metadata(monkeypatch)
    shells = background.BackgroundShells(tmp_path / "shells")
    handoff = kinds.BackgroundHandoff(
        argv=("sleep", "60"),
        handle="42",
        stdout="",
        stderr="",
        duration_s=900.0,
    )

    with pytest.raises(background.BackgroundError, match="could not record"):
        shells.adopt(handoff, session=cast(Any, session))

    assert session.stopped == ["42"]
    assert shells.roster() == []


def test_adopt_retains_a_command_when_its_host_log_and_cleanup_fail(tmp_path: pathlib.Path) -> None:
    """A failed cleanup remains reachable for a later stop and teardown retry."""
    session = _Session(frozenset({777}))
    shells = background.BackgroundShells(tmp_path / "shells")
    (shells.log_root / "bg1").mkdir()
    handoff = kinds.BackgroundHandoff(
        argv=("sleep", "60"),
        handle="42",
        stdout="",
        stderr="",
        duration_s=900.0,
    )

    with pytest.raises(background.BackgroundError, match="cleanup failed"):
        shells.adopt(handoff, session=cast(Any, session))

    assert [view.state for view in shells.roster()] == ["stop failed"]
    session.survivors = frozenset()
    shells.stop("bg1")
    assert session.stopped == ["42", "42"]


def test_the_roster_reads_process_state_live(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The roster follows a command's live state through start and stop."""
    job = _Job()

    def start_in_jail(*_a: object, **_k: object) -> _Job:
        return job

    monkeypatch.setattr(jail_jobs, "start_in_jail", start_in_jail)
    shells = background.BackgroundShells(tmp_path / "shells")
    assert shells.roster() == []
    shells.start(("sleep", "60"), lambda _a, _rw: cast(kinds.JailPolicy, object()))
    assert [view.state for view in shells.roster()] == ["running"]
    shells.stop_all()
    assert [view.state for view in shells.roster()] == ["stopped"]
