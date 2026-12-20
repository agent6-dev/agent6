# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The launcher's `spawn` request and its client: commands started on passed descriptors."""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import errno
import json
import os
import pathlib
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Generator

import pytest

from agent6 import kinds
from agent6.sandbox import jail_launcher, jail_spawn

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="requires the Linux spawn channel and pidfds"
)

# No test here asserts a boundary (paths, network, /proc), so `none` runs every one.
_LEVELS = [pytest.param("full", marks=pytest.mark.needs_namespaces), "partial", "none"]
# Every descriptor the command holds, found without /proc: `partial` grants a command none.
_OPEN_FDS = (
    "import os\n"
    "for fd in range(1024):\n"
    "    try:\n"
    "        os.fstat(fd)\n"
    "    except OSError:\n"
    "        continue\n"
    "    print(fd)\n"
)


@dataclasses.dataclass(frozen=True, slots=True)
class _Call:
    stdin: int
    stdout: int
    stderr: int
    channel: socket.socket


@contextlib.contextmanager
def _launcher(root: pathlib.Path, isolation: kinds.IsolationLevel) -> Generator[socket.socket]:
    """Serve with a spawn socket and yield the caller's end of it."""
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    proc = subprocess.Popen(
        [str(jail_launcher.require_jail_binary()), "--spawn-fd", str(theirs.fileno())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(theirs.fileno(),),
        start_new_session=True,
    )
    theirs.close()
    assert proc.stdin is not None and proc.stdout is not None
    try:
        spec = jail_launcher.policy_spec(
            kinds.JailPolicy(cwd=root, argv=(), isolation=isolation, network="none")
        )
        proc.stdin.write((json.dumps({**spec, "mode": "serve"}) + "\n").encode())
        proc.stdin.flush()
        ready = json.loads(proc.stdout.readline())
        assert ready["protocol"] == 5 and ready["spawn"] is True, ready
        yield ours
    finally:
        ours.close()
        proc.stdin.close()
        try:
            assert proc.wait(timeout=15) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()


def _request(root: pathlib.Path, argv: list[bytes], **fields: object) -> dict[str, object]:
    return {
        "argv": [arg.decode("latin-1") for arg in argv],
        "env": [],
        "cwd": str(root),
        "timeout_s": 30.0,
        "memory_limit_mib": 0,
        **fields,
    }


def _spawn(spawn: socket.socket, request: dict[str, object], *, extra: int = 0) -> _Call:
    """Send three pipes and a channel, then the request; `extra` descriptors follow the four."""
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    ours, theirs = socket.socketpair()
    spare = [os.open(os.devnull, os.O_RDONLY) for _ in range(extra)]
    socket.send_fds(spawn, [b"\0"], [in_r, out_w, err_w, theirs.fileno(), *spare])
    for fd in (in_r, out_w, err_w, *spare):
        os.close(fd)
    theirs.close()
    _send_request(ours, request)
    return _Call(in_w, out_r, err_r, ours)


def _send_request(channel: socket.socket, request: dict[str, object]) -> None:
    # A dropped message closes the channel, perhaps before the request is written.
    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
        channel.sendall((json.dumps(request) + "\n").encode())


def _end(call: _Call, timeout: float = 15.0) -> dict[str, object] | None:
    """Read the end frame; None when the channel closed without one."""
    call.channel.settimeout(timeout)
    data = b""
    while not data.endswith(b"\n"):
        try:
            chunk = call.channel.recv(65536)
        except ConnectionResetError:
            # The peer closed with our request unread.
            return None
        if not chunk:
            return None
        data += chunk
    return json.loads(data)


def _read_to_end(fd: int, timeout: float = 15.0) -> bytes:
    deadline = time.monotonic() + timeout
    data = b""
    os.set_blocking(fd, False)
    while time.monotonic() < deadline:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            time.sleep(0.01)
            continue
        if not chunk:
            return data
        data += chunk
    raise AssertionError(f"no end of the pipe within {timeout} s; read {data!r}")


def _close(call: _Call) -> None:
    for fd in (call.stdin, call.stdout, call.stderr):
        with contextlib.suppress(OSError):
            os.close(fd)
    call.channel.close()


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_spawned_command_reads_and_writes_the_passed_pipes(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    data = bytes(range(256)) * 64
    with _launcher(tmp_path, isolation) as spawn:
        call = _spawn(spawn, _request(tmp_path, [b"/bin/cat"]))
        os.write(call.stdin, data)
        os.close(call.stdin)
        assert _read_to_end(call.stdout) == data
        assert _end(call) == {"returncode": 0, "timed_out": False, "survivors": [], "signal": None}
        _close(call)


@pytest.mark.parametrize("extra", [-1, 1], ids=["three", "five"])
@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_message_without_exactly_four_descriptors_starts_nothing(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, extra: int
) -> None:
    """Three descriptors, or five that the kernel cuts to four, start no worker."""
    marker = tmp_path / "ran"
    with _launcher(tmp_path, isolation) as spawn:
        if extra < 0:
            # Three: stdin, stdout and the channel, so a started worker could still answer.
            in_r, in_w = os.pipe()
            out_r, out_w = os.pipe()
            ours, theirs = socket.socketpair()
            socket.send_fds(spawn, [b"\0"], [in_r, out_w, theirs.fileno()])
            for fd in (in_r, out_w):
                os.close(fd)
            theirs.close()
            _send_request(ours, _request(tmp_path, [b"/bin/touch", b"ran"]))
            call = _Call(in_w, out_r, os.open(os.devnull, os.O_RDONLY), ours)
        else:
            call = _spawn(spawn, _request(tmp_path, [b"/bin/touch", b"ran"]), extra=extra)
        assert _end(call) is None
        assert _read_to_end(call.stdout) == b""
        _close(call)
    assert not marker.exists()


@pytest.mark.parametrize("kind", ["directory", "file"])
@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_directory_or_a_file_descriptor_starts_nothing(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, kind: str
) -> None:
    """A host directory handed into a `full` jail could reach outside its root."""
    marker = tmp_path / "ran"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_text("secret")
    flags = os.O_RDONLY | (os.O_DIRECTORY if kind == "directory" else 0)
    refused = os.open(outside if kind == "directory" else outside / "file", flags)
    with _launcher(tmp_path, isolation) as spawn:
        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()
        ours, theirs = socket.socketpair()
        socket.send_fds(spawn, [b"\0"], [refused, out_w, err_w, theirs.fileno()])
        for fd in (refused, out_w, err_w):
            os.close(fd)
        theirs.close()
        _send_request(ours, _request(tmp_path, [b"/bin/touch", b"ran"]))
        call = _Call(os.open(os.devnull, os.O_WRONLY), out_r, err_r, ours)
        assert _end(call) is None
        _close(call)
    assert not marker.exists()


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_command_holds_its_three_streams_and_not_the_channel(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _launcher(tmp_path, isolation) as spawn:
        argv = [b"/usr/bin/python3", b"-I", b"-c", _OPEN_FDS.encode()]
        call = _spawn(spawn, _request(tmp_path, argv))
        os.close(call.stdin)
        assert _read_to_end(call.stdout).split() == [b"0", b"1", b"2"]
        assert _end(call) == {"returncode": 0, "timed_out": False, "survivors": [], "signal": None}
        _close(call)


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_grandchild_holding_stdout_does_not_hold_the_end(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The end frame arrives after the worker kills what the command left, not after 30 s."""
    with _launcher(tmp_path, isolation) as spawn:
        start = time.monotonic()
        argv = [b"/bin/sh", b"-c", b"setsid sleep 30 & echo started"]
        call = _spawn(spawn, _request(tmp_path, argv))
        assert _end(call) == {"returncode": 0, "timed_out": False, "survivors": [], "signal": None}
        assert _read_to_end(call.stdout) == b"started\n"
        assert time.monotonic() - start < 10
        _close(call)


@pytest.mark.parametrize(
    ("control", "signum"), [(b"t", signal.SIGTERM), (b"c", signal.SIGKILL)], ids=["term", "kill"]
)
@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_control_byte_ends_the_command(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, control: bytes, signum: int
) -> None:
    with _launcher(tmp_path, isolation) as spawn:
        call = _spawn(spawn, _request(tmp_path, [b"/bin/sh", b"-c", b"echo up; exec sleep 30"]))
        assert os.read(call.stdout, 3) == b"up\n"
        call.channel.sendall(control)
        assert _end(call, timeout=10) == {
            "returncode": 128 + signum,
            "timed_out": False,
            "survivors": [],
            "signal": signum,
        }
        _close(call)


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_closed_channel_kills_the_command(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _launcher(tmp_path, isolation) as spawn:
        call = _spawn(spawn, _request(tmp_path, [b"/bin/sh", b"-c", b"echo up; exec sleep 30"]))
        assert os.read(call.stdout, 3) == b"up\n"
        call.channel.close()
        assert _read_to_end(call.stdout, timeout=10) == b""
        _close(call)


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_deadline_kills_the_command(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _launcher(tmp_path, isolation) as spawn:
        call = _spawn(spawn, _request(tmp_path, [b"/bin/sleep", b"30"], timeout_s=0.5))
        assert _end(call, timeout=10) == {
            "returncode": 124,
            "timed_out": True,
            "survivors": [],
            "signal": signal.SIGKILL,
        }
        _close(call)


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_deadline_past_its_range_starts_nothing(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _launcher(tmp_path, isolation) as spawn:
        call = _spawn(spawn, _request(tmp_path, [b"/bin/touch", b"ran"], timeout_s=1e300))
        assert _end(call) == {"error": "timeout_s is out of range: 1e300", "survivors": []}
        _close(call)
    assert not (tmp_path / "ran").exists()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"argv": ["/bin/echo", "a\0b"]}, "nul byte"),
        ({"env": [["A\0", "b"]]}, "nul byte"),
        ({"cwd": "/\0"}, "nul byte"),
        ({"argv": ["/bin/echo", "Ā"]}, "U+0000 to U+00FF"),
        ({"cwd": "relative"}, "absolute path"),
        ({"argv": []}, "empty argv"),
        ({"stdin": "x"}, "unknown field"),
    ],
    ids=["nul-argv", "nul-env", "nul-cwd", "wide", "relative-cwd", "no-argv", "unknown"],
)
def test_a_request_the_worker_cannot_run_ends_with_its_reason(
    tmp_path: pathlib.Path, change: dict[str, object], reason: str
) -> None:
    with _launcher(tmp_path, "partial") as spawn:
        request = _request(tmp_path, [b"/bin/true"])
        call = _spawn(spawn, {**request, **change})
        end = _end(call)
        assert end is not None and reason in str(end["error"]), end
        assert end["survivors"] == []
        _close(call)


def test_a_run_answer_keeps_its_shape(tmp_path: pathlib.Path) -> None:
    """Only a spawn's end frame names the signal; a run's answer has no `signal`."""
    spec = jail_launcher.policy_spec(
        kinds.JailPolicy(cwd=tmp_path, argv=(), isolation="partial", network="none")
    )
    run = {
        "kind": "run",
        "id": 1,
        "argv": ["/bin/sh", "-c", "kill -TERM $$"],
        "memory_limit_mib": 0,
    }
    with subprocess.Popen(
        [str(jail_launcher.require_jail_binary())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        start_new_session=True,
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write((json.dumps({**spec, "mode": "serve"}) + "\n").encode())
        proc.stdin.write((json.dumps(run) + "\n").encode())
        proc.stdin.flush()
        assert json.loads(proc.stdout.readline())["ready"] is True
        answer = json.loads(proc.stdout.readline())
        proc.stdin.close()
        assert proc.wait(timeout=15) == 0
    assert sorted(answer) == [
        "id",
        "instance",
        "returncode",
        "stderr",
        "stdout",
        "survivors",
        "timed_out",
    ]
    assert answer["returncode"] == 128 + signal.SIGTERM


def test_a_spawn_socket_needs_a_serving_launcher(tmp_path: pathlib.Path) -> None:
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with ours, theirs:
        spec = jail_launcher.policy_spec(kinds.JailPolicy(cwd=tmp_path, argv=("/bin/true",)))
        result = subprocess.run(
            [str(jail_launcher.require_jail_binary()), "--spawn-fd", str(theirs.fileno())],
            input=(json.dumps({**spec, "isolation": "partial"}) + "\n").encode(),
            capture_output=True,
            pass_fds=(theirs.fileno(),),
            timeout=15,
            check=False,
        )
    assert result.returncode == 2
    assert b'--spawn-fd needs mode = "serve"' in result.stderr


@contextlib.contextmanager
def _spawner(
    root: pathlib.Path, isolation: kinds.IsolationLevel, timeout_s: float = 600.0
) -> Generator[jail_spawn.Spawner]:
    policy = kinds.JailPolicy(
        cwd=root, argv=(), isolation=isolation, network="none", timeout_s=timeout_s
    )
    spawner = jail_spawn.Spawner.open(policy)
    try:
        yield spawner
    finally:
        assert spawner.close() == ""


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_client_carries_every_byte_value_both_ways(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    data = bytes(range(256)) * 1024
    with _spawner(tmp_path, isolation) as spawner:
        proc = spawner.spawn(["/bin/cat"], env=(), cwd=tmp_path)
        assert proc.communicate(data, timeout=30) == (data, b"")
    assert proc.returncode == 0


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_client_reads_a_100_mb_stdout(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _spawner(tmp_path, isolation) as spawner:
        argv = ["/usr/bin/head", "-c", "100000000", "/dev/zero"]
        out, err = spawner.spawn(argv, env=(), cwd=tmp_path).communicate(timeout=60)
    assert (len(out), out.count(0), err) == (100_000_000, 100_000_000, b"")


@pytest.mark.parametrize("isolation", _LEVELS)
def test_names_that_are_not_utf8_reach_the_command_unchanged(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    name = b"caf\xe9\xff"
    (tmp_path / os.fsdecode(name)).mkdir()
    cwd = os.fsencode(tmp_path) + b"/" + name
    with _spawner(tmp_path, isolation) as spawner:
        argv = [b"/bin/sh", b"-c", b'printf "%s|%s|" "$1" "$NAME"; pwd', b"sh", name]
        proc = spawner.spawn(argv, env=[(b"NAME", name)], cwd=cwd)
        assert proc.communicate(timeout=30) == (name + b"|" + name + b"|" + cwd + b"\n", b"")


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_reader_that_closes_early_ends_the_command(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _spawner(tmp_path, isolation) as spawner:
        proc = spawner.spawn(["/usr/bin/yes"], env=(), cwd=tmp_path)
        assert proc.stdout.read(4) == b"y\ny\n"
        proc.stdout.close()
        assert proc.wait(timeout=10) == -signal.SIGPIPE


@pytest.mark.parametrize(
    ("method", "returncode"), [("terminate", -15), ("kill", -9)], ids=["term", "kill"]
)
@pytest.mark.parametrize("isolation", _LEVELS)
def test_terminate_and_kill_end_the_command(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, method: str, returncode: int
) -> None:
    with _spawner(tmp_path, isolation) as spawner:
        proc = spawner.spawn(["/bin/sh", "-c", "echo up; exec sleep 30"], env=(), cwd=tmp_path)
        assert proc.stdout.readline() == b"up\n"
        getattr(proc, method)()
        assert proc.wait(timeout=10) == returncode


@pytest.mark.parametrize("isolation", _LEVELS)
def test_poll_reads_none_until_the_end_frame(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A git stream's reader asks `poll` whether git still runs, as it asks a `Popen`."""
    with _spawner(tmp_path, isolation) as spawner:
        proc = spawner.spawn(["/bin/sh", "-c", "read line; exit 3"], env=(), cwd=tmp_path)
        assert proc.poll() is None
        proc.stdin.write(b"\n")
        proc.stdin.flush()
        deadline = time.monotonic() + 10
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert proc.poll() == 3


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_with_block_closes_the_pipes_and_waits(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A git stream's reader starts git in a `with` block, as it starts a `Popen`."""
    with _spawner(tmp_path, isolation) as spawner:
        argv = ["/bin/sh", "-c", "echo up; exec sleep 30"]
        with spawner.spawn(argv, env=(), cwd=tmp_path) as proc:
            assert proc.stdout.readline() == b"up\n"
            proc.kill()
    assert proc.returncode == -signal.SIGKILL
    assert proc.stdin.closed and proc.stdout.closed and proc.stderr.closed


@pytest.mark.parametrize("isolation", _LEVELS)
def test_an_exit_code_is_not_a_signal(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _spawner(tmp_path, isolation) as spawner:
        proc = spawner.spawn(["/bin/sh", "-c", "exit 137"], env=(), cwd=tmp_path)
        assert proc.wait(timeout=10) == 137


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_deadline_reads_as_timed_out_and_the_kill(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _spawner(tmp_path, isolation, timeout_s=0.5) as spawner:
        proc = spawner.spawn(["/bin/sleep", "30"], env=(), cwd=tmp_path)
        assert proc.wait(timeout=10) == -signal.SIGKILL
        assert proc.timed_out


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_timed_out_communicate_goes_on_after_a_kill(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The shape `vcs/git/command.py` drives: a timeout, then kill, then communicate again."""
    with _spawner(tmp_path, isolation) as spawner:
        proc = spawner.spawn(["/bin/sh", "-c", "echo up; exec sleep 30"], env=(), cwd=tmp_path)
        with pytest.raises(subprocess.TimeoutExpired):
            proc.communicate(timeout=1)
        proc.kill()
        assert proc.communicate(timeout=10) == (b"up\n", b"")
    assert proc.returncode == -9


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_daemon_left_behind_is_gone_when_the_call_returns(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The daemon holds stderr, so stderr's end at once means the daemon is dead."""
    with _spawner(tmp_path, isolation) as spawner:
        argv = ["/bin/sh", "-c", "setsid sleep 300 >/dev/null & echo started"]
        proc = spawner.spawn(argv, env=(), cwd=tmp_path)
        assert proc.wait(timeout=10) == 0
        assert select.select([proc.stderr], [], [], 0)[0]
        assert proc.stderr.read() == b""
        assert proc.stdout.read() == b"started\n"


@pytest.mark.parametrize("isolation", _LEVELS)
def test_eight_threads_spawn_at_once(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    payloads = [os.urandom(1 << 20) for _ in range(8)]
    start = threading.Barrier(len(payloads))
    with _spawner(tmp_path, isolation) as spawner:

        def call(data: bytes) -> tuple[bytes, int | None]:
            start.wait(timeout=10)
            proc = spawner.spawn(["/bin/cat"], env=(), cwd=tmp_path)
            out, _ = proc.communicate(data, timeout=60)
            return out, proc.returncode

        with concurrent.futures.ThreadPoolExecutor(len(payloads)) as pool:
            results = list(pool.map(call, payloads))
    assert results == [(data, 0) for data in payloads]


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_supervisor_that_dies_gives_an_error_not_a_hang(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    policy = kinds.JailPolicy(cwd=tmp_path, argv=(), isolation=isolation, network="none")
    spawner = jail_spawn.Spawner.open(policy)
    try:
        proc = spawner.spawn(["/bin/sh", "-c", "echo up; exec sleep 30"], env=(), cwd=tmp_path)
        assert proc.stdout.readline() == b"up\n"
        spawner.session._proc.kill()
        with pytest.raises(jail_launcher.JailUnavailableError, match="supervisor ended"):
            proc.wait(timeout=10)
        # The closed channel ends the command even where its worker outlived the supervisor.
        assert select.select([proc.stdout], [], [], 10)[0]
        assert proc.stdout.read() == b""
        with pytest.raises(jail_launcher.JailUnavailableError, match="supervisor ended"):
            proc.wait()
    finally:
        assert spawner.close() != ""


def test_a_closed_spawner_starts_nothing(tmp_path: pathlib.Path) -> None:
    with _spawner(tmp_path, "partial") as spawner:
        pass
    with pytest.raises(jail_launcher.JailUnavailableError, match="spawner is closed"):
        spawner.spawn(["/bin/true"], env=(), cwd=tmp_path)


@pytest.mark.parametrize("isolation", _LEVELS)
def test_closing_the_spawner_kills_what_runs(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _spawner(tmp_path, isolation) as spawner:
        proc = spawner.spawn(["/bin/sh", "-c", "echo up; exec sleep 30"], env=(), cwd=tmp_path)
        assert proc.stdout.readline() == b"up\n"
    assert select.select([proc.stdout], [], [], 10)[0]
    assert proc.stdout.read() == b""
    with pytest.raises(jail_launcher.JailUnavailableError):
        proc.wait(timeout=10)


def test_a_spawn_that_cannot_make_its_pipes_leaks_no_descriptor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The third pipe fails with EMFILE: the two made before it close, and the error is ours."""
    made = 0
    real_pipe = os.pipe

    def pipe() -> tuple[int, int]:
        nonlocal made
        made += 1
        if made == 3:
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
        return real_pipe()

    with _spawner(tmp_path, "partial") as spawner:
        before = set(pathlib.Path("/proc/self/fd").iterdir())
        monkeypatch.setattr(os, "pipe", pipe)
        with pytest.raises(jail_launcher.JailUnavailableError, match="Too many open files"):
            spawner.spawn(["/bin/true"], env=(), cwd=tmp_path)
        monkeypatch.undo()
        assert set(pathlib.Path("/proc/self/fd").iterdir()) == before
        assert made == 3


def test_a_channel_closed_by_a_dead_supervisor_names_the_supervisor() -> None:
    """The channel's end and the launcher's end are both ready: the launcher's end is the reason."""
    ours, theirs = socket.socketpair()
    theirs.close()
    launcher = subprocess.Popen(["/bin/true"])
    os.waitid(os.P_PID, launcher.pid, os.WEXITED | os.WNOWAIT)
    ends = [os.pipe() for _ in range(3)]
    pipes = (
        os.fdopen(ends[0][1], "wb"),
        os.fdopen(ends[1][0], "rb"),
        os.fdopen(ends[2][0], "rb"),
    )
    for fd in (ends[0][0], ends[1][1], ends[2][1]):
        os.close(fd)
    proc = jail_spawn.SpawnedProcess((b"/bin/true",), pipes, ours, os.pidfd_open(launcher.pid))
    try:
        with pytest.raises(jail_launcher.JailUnavailableError, match="supervisor ended"):
            proc.wait(timeout=5)
    finally:
        for pipe in pipes:
            pipe.close()
        launcher.wait()
